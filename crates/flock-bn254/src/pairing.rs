//! BN254 optimal Ate Miller loop and final exponentiation as field constraints.
use crate::trace::Wire;
use crate::{
    extension::{Context, Element, Fp, Fp2, Fp6, Fp12},
    group::Point,
};
use ark_bn254::{Config, Fq, G2Affine, g2};
use ark_ec::{
    AffineRepr,
    bn::{BnConfig, G2Prepared},
    short_weierstrass::SWCurveConfig,
};
use ark_ff::Field;

type Line = (Fp2, Fp2, Fp2);
pub struct Prepared {
    lines: Vec<Line>,
    infinity: Wire,
}
struct Hom {
    x: Fp2,
    y: Fp2,
    z: Fp2,
}
impl Hom {
    fn double(&mut self, c: &Context<'_>) -> Line {
        let half = Fp::constant(c, Fq::from(2u64).inverse().unwrap());
        let a = self.x.mul(c, &self.y).scale(c, &half);
        let b = self.y.square(c);
        let d = self.z.square(c);
        let e = Fp2::constant(c, g2::Config::COEFF_B).mul(c, &d.triple(c));
        let f = e.triple(c);
        let g = b.add(c, &f).scale(c, &half);
        let h = self.y.add(c, &self.z).square(c).sub(c, &b).sub(c, &d);
        let i = e.sub(c, &b);
        let j = self.x.square(c);
        self.x = a.mul(c, &b.sub(c, &f));
        self.y = g.square(c).sub(c, &e.square(c).triple(c));
        self.z = b.mul(c, &h);
        (h.neg(c), j.triple(c), i)
    }
    fn add(&mut self, c: &Context<'_>, q: &Point<Fp2>) -> Line {
        let theta = self.y.sub(c, &q.y.mul(c, &self.z));
        let lambda = self.x.sub(c, &q.x.mul(c, &self.z));
        let d = theta.square(c);
        let e = lambda.square(c);
        let f = lambda.mul(c, &e);
        let g = self.z.mul(c, &d);
        let h = self.x.mul(c, &e);
        let i = f.add(c, &g).sub(c, &h.double(c));
        self.x = lambda.mul(c, &i);
        self.y = theta.mul(c, &h.sub(c, &i)).sub(c, &f.mul(c, &self.y));
        self.z = self.z.mul(c, &f);
        let j = theta.mul(c, &q.x).sub(c, &lambda.mul(c, &q.y));
        (lambda, theta.neg(c), j)
    }
}
impl Prepared {
    pub fn variable(c: &Context<'_>, q: &Point<Fp2>) -> Self {
        let infinity = q.is_infinity(c);
        // The unused infinity branch follows a finite generator trajectory.
        let q = Point::select(
            c,
            infinity,
            &Point::<Fp2>::from_native(c, G2Affine::generator()),
            q,
        );
        let neg = q.neg(c);
        let mut r = Hom {
            x: q.x.clone(),
            y: q.y.clone(),
            z: Fp2::one(c),
        };
        let mut lines = Vec::new();
        for bit in Config::ATE_LOOP_COUNT.iter().rev().skip(1) {
            lines.push(r.double(c));
            match bit {
                1 => lines.push(r.add(c, &q)),
                -1 => lines.push(r.add(c, &neg)),
                _ => {}
            }
        }
        let q1 = q.psi(c);
        let q2 = q1.psi(c).neg(c);
        lines.push(r.add(c, &q1));
        lines.push(r.add(c, &q2));
        Self { lines, infinity }
    }
    /// Only fixed verification-key G2 points may be supplied here.
    pub fn constant(c: &Context<'_>, q: G2Affine) -> Self {
        let prepared = G2Prepared::<Config>::from(q);
        let infinity =
            c.b.add_constant_64(if prepared.infinity { u64::MAX } else { 0 });
        let lines = if prepared.infinity {
            G2Prepared::<Config>::from(G2Affine::generator()).ell_coeffs
        } else {
            prepared.ell_coeffs
        };
        Self {
            infinity,
            lines: lines
                .into_iter()
                .map(|(a, b, d)| {
                    (
                        Fp2::constant(c, a),
                        Fp2::constant(c, b),
                        Fp2::constant(c, d),
                    )
                })
                .collect(),
        }
    }
}
fn apply(c: &Context<'_>, f: &Fp12, p: &Point<Fp>, q: &Prepared, index: usize) -> Fp12 {
    let (a, b, d) = &q.lines[index];
    let next = f.mul_034(c, &a.scale(c, &p.y), &b.scale(c, &p.x), d);
    Fp12::select(c, c.b.bor(p.is_infinity(c), q.infinity), f, &next)
}
pub fn miller_loop(c: &Context<'_>, pairs: &[(&Point<Fp>, &Prepared)]) -> Fp12 {
    #[cfg(test)]
    MILLER_PAIRS.with(|calls| calls.borrow_mut().push(pairs.len()));
    let mut f = Fp12::one(c);
    let mut index = 0;
    for i in (1..Config::ATE_LOOP_COUNT.len()).rev() {
        if i != Config::ATE_LOOP_COUNT.len() - 1 {
            f = f.square(c);
        }
        for &(p, q) in pairs {
            f = apply(c, &f, p, q, index);
        }
        index += 1;
        if Config::ATE_LOOP_COUNT[i - 1] != 0 {
            for &(p, q) in pairs {
                f = apply(c, &f, p, q, index);
            }
            index += 1;
        }
    }
    for _ in 0..2 {
        for &(p, q) in pairs {
            f = apply(c, &f, p, q, index);
        }
        index += 1;
    }
    f
}

/// Granger–Scott squaring. Callers must enforce membership in the subgroup of
/// order q⁴−q²+1, either by the easy exponent or explicit field equations.
pub(crate) fn cyclotomic_square(c: &Context<'_>, f: &Fp12) -> Fp12 {
    fn pair(c: &Context<'_>, a: &Fp2, b: &Fp2) -> (Fp2, Fp2) {
        let tmp = a.mul(c, b);
        (
            a.add(c, b)
                .mul(c, &b.nonresidue(c).add(c, a))
                .sub(c, &tmp)
                .sub(c, &tmp.nonresidue(c)),
            tmp.double(c),
        )
    }
    let (t0, t1) = pair(c, &f.c0.c0, &f.c1.c1);
    let (t2, t3) = pair(c, &f.c1.c0, &f.c0.c2);
    let (t4, t5) = pair(c, &f.c0.c1, &f.c1.c2);
    Fp12 {
        c0: Fp6 {
            c0: t0.triple(c).sub(c, &f.c0.c0.double(c)),
            c1: t2.triple(c).sub(c, &f.c0.c1.double(c)),
            c2: t4.triple(c).sub(c, &f.c0.c2.double(c)),
        },
        c1: Fp6 {
            c0: t5.nonresidue(c).triple(c).add(c, &f.c1.c0.double(c)),
            c1: t1.triple(c).add(c, &f.c1.c1.double(c)),
            c2: t3.triple(c).add(c, &f.c1.c2.double(c)),
        },
    }
}
fn exp_neg_x(c: &Context<'_>, f: &Fp12) -> Fp12 {
    let x = 4965661367192848881u64;
    let mut out = f.clone();
    for i in (0..62).rev() {
        out = cyclotomic_square(c, &out);
        if (x >> i) & 1 == 1 {
            out = out.mul(c, f);
        }
    }
    out.conjugate(c)
}
/// The inversion constraint rejects zero Miller outputs. All exponent steps are constrained.
pub fn final_exponentiation(c: &Context<'_>, f: &Fp12) -> Fp12 {
    #[cfg(test)]
    FINAL_EXPONENTIATIONS.with(|count| count.set(count.get() + 1));
    let r = f.conjugate(c).mul(c, &f.inverse(c));
    let r = r.frobenius(c, 2).mul(c, &r);
    let y0 = exp_neg_x(c, &r);
    let y1 = cyclotomic_square(c, &y0);
    let y2 = cyclotomic_square(c, &y1);
    let y3 = y2.mul(c, &y1);
    let y4 = exp_neg_x(c, &y3);
    let y5 = cyclotomic_square(c, &y4);
    let y6 = exp_neg_x(c, &y5).conjugate(c);
    let y3 = y3.conjugate(c);
    let y7 = y6.mul(c, &y4);
    let y8 = y7.mul(c, &y3);
    let y9 = y8.mul(c, &y1);
    let y10 = y8.mul(c, &y4);
    let y11 = y10.mul(c, &r);
    let y13 = y9.frobenius(c, 1).mul(c, &y11);
    let y14 = y8.frobenius(c, 2).mul(c, &y13);
    r.conjugate(c).mul(c, &y9).frobenius(c, 3).mul(c, &y14)
}

#[cfg(test)]
thread_local! {
    static MILLER_PAIRS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    static FINAL_EXPONENTIATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_final_exponentiations() {
    FINAL_EXPONENTIATIONS.with(|count| count.set(0));
    MILLER_PAIRS.with(|calls| calls.borrow_mut().clear());
}

#[cfg(test)]
pub(crate) fn final_exponentiations() -> usize {
    FINAL_EXPONENTIATIONS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn miller_pairs() -> Vec<usize> {
    MILLER_PAIRS.with(|calls| calls.borrow().clone())
}
