//! BN254 optimal Ate Miller loop and final exponentiation as field constraints.
use crate::trace::{BigUint, OpKind, Wire};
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
/// Each pair (a, b) squares a + b·s in Fp4 with t = ab, w = (a+b)(a+ξb), so
/// a² + ξb² = w − t − ξt; one exact relation forms the sums and one the two
/// output components 3(a² + ξb²) − 2x and 3·2ab + 2y (·ξ for c1.c0).
pub(crate) fn cyclotomic_square(c: &Context<'_>, f: &Fp12) -> Fp12 {
    fn fp2(v: &[BigUint]) -> Fp2 {
        Fp2 {
            c0: Fp(v[0].clone()),
            c1: Fp(v[1].clone()),
        }
    }
    fn pair(c: &Context<'_>, a: &Fp2, b: &Fp2, x: &Fp2, y: &Fp2, outputs: OpKind) -> (Fp2, Fp2) {
        let t = a.mul(c, b);
        let s = c.b.linear(OpKind::CyclotomicSums, &[&a.c0.0, &a.c1.0, &b.c0.0, &b.c1.0]);
        let w = fp2(&s[..2]).mul(c, &fp2(&s[2..]));
        let r = c.b.linear(
            outputs,
            &[
                &w.c0.0, &w.c1.0, &t.c0.0, &t.c1.0, &x.c0.0, &x.c1.0, &y.c0.0, &y.c1.0,
            ],
        );
        (fp2(&r[..2]), fp2(&r[2..]))
    }
    let (g, h) = (&f.c0, &f.c1);
    let (c0c0, c1c1) = pair(c, &g.c0, &h.c1, &g.c0, &h.c1, OpKind::CyclotomicOutputs);
    let (c0c1, c1c2) = pair(c, &h.c0, &g.c2, &g.c1, &h.c2, OpKind::CyclotomicOutputs);
    let (c0c2, c1c0) = pair(c, &g.c1, &h.c2, &g.c2, &h.c0, OpKind::CyclotomicOutputsXi);
    Fp12 {
        c0: Fp6 {
            c0: c0c0,
            c1: c0c1,
            c2: c0c2,
        },
        c1: Fp6 {
            c0: c1c0,
            c1: c1c1,
            c2: c1c2,
        },
    }
}
/// Signed `w = 4` wNAF scalar exponentiation in the cyclotomic subgroup
/// (`Fp12::conjugate` gives exact inversion).
pub(crate) fn cyclotomic_exp_u128(c: &Context<'_>, base: &Fp12, exp: u128) -> Fp12 {
    if exp == 0 {
        return Fp12::one(c);
    }
    let mut d = exp;
    let mut digits = Vec::new();
    while d != 0 {
        let digit = if d & 1 == 0 {
            0i8
        } else {
            let rem = (d & 15) as i8;
            if rem >= 8 { rem - 16 } else { rem }
        };
        digits.push(digit);
        d = if digit < 0 {
            (d >> 1) + ((-digit) as u128 >> 1) + 1
        } else {
            (d - digit as u128) >> 1
        };
    }
    let p1 = base.clone();
    let p2 = cyclotomic_square(c, &p1);
    let p3 = p1.mul(c, &p2);
    let p5 = p3.mul(c, &p2);
    let p7 = p5.mul(c, &p2);
    let odd_pos = [p1, p3, p5, p7];
    let mut odd_neg: [Option<Fp12>; 4] = [None, None, None, None];
    let d_top = *digits.last().expect("nonzero exponent");
    debug_assert!(matches!(d_top, 1 | 3 | 5 | 7));
    let mut out = odd_pos[((d_top - 1) / 2) as usize].clone();
    for &digit in digits[..digits.len() - 1].iter().rev() {
        out = cyclotomic_square(c, &out);
        if digit != 0 {
            let idx = (digit.unsigned_abs() as usize - 1) / 2;
            let term = if digit > 0 {
                &odd_pos[idx]
            } else {
                odd_neg[idx].get_or_insert_with(|| odd_pos[idx].conjugate(c))
            };
            out = out.mul(c, term);
        }
    }
    out
}

fn exp_neg_x(c: &Context<'_>, f: &Fp12) -> Fp12 {
    let x = 4965661367192848881u128;
    cyclotomic_exp_u128(c, f, x).conjugate(c)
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

#[cfg(test)]
mod cyclotomic_cost_tests {
    use super::*;
    use crate::tables::Kind;
    use crate::trace::{CircuitBuilder, FieldModulus, OpKind};

    #[test]
    fn cyclotomic_square_is_six_products_and_six_linear_rows() {
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let x = Fp12::witness(&c);
        let before = b.operation_counts();
        cyclotomic_square(&c, &x);
        let after = b.operation_counts();
        let delta = |k: OpKind| after.get(&k).copied().unwrap_or(0) - before.get(&k).copied().unwrap_or(0);
        let total = after.values().sum::<usize>() - before.values().sum::<usize>();
        let add = OpKind::Field(FieldModulus::Base, Kind::Add);
        let sub = OpKind::Field(FieldModulus::Base, Kind::Sub);
        println!(
            "CYCLOTOMIC_SQUARE_OPS total={total} fp2_mul={} add={} sub={} nonresidue={}",
            delta(OpKind::Fp2Mul), delta(add), delta(sub), delta(OpKind::Fp2Nonresidue)
        );
        assert_eq!(delta(OpKind::Fp2Mul), 6);
        assert_eq!([delta(add), delta(sub), delta(OpKind::Fp2Nonresidue)], [0, 0, 0]);
        assert_eq!(total, 12, "six Fp2 products, three sum rows and three output rows");
    }

    #[test]
    fn wnaf4_cyclotomic_exp_and_exp_neg_x_match_ark_and_reject_forgeries() {
        use ark_bn254::{Bn254, Fq12, G1Affine, G2Affine};
        use ark_ec::{AffineRepr, pairing::Pairing};
        use ark_ff::{Field, CyclotomicMultSubgroup};

        let g = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let prime = g.pow([7u64]);
        // Also test an element in the cyclotomic subgroup that is not in r-torsion.
        let unit = {
            let a = Fq12::new(
                ark_bn254::Fq6::new(
                    ark_bn254::Fq2::new(Fq::from(2u64), Fq::from(3u64)),
                    ark_bn254::Fq2::new(Fq::from(5u64), Fq::from(7u64)),
                    ark_bn254::Fq2::new(Fq::from(11u64), Fq::from(13u64)),
                ),
                ark_bn254::Fq6::new(
                    ark_bn254::Fq2::new(Fq::from(17u64), Fq::from(19u64)),
                    ark_bn254::Fq2::new(Fq::from(23u64), Fq::from(29u64)),
                    ark_bn254::Fq2::new(Fq::from(31u64), Fq::from(37u64)),
                ),
            );
            let u = a.frobenius_map(6) * a.inverse().unwrap();
            u.frobenius_map(2) * u
        };

        // Test exponents covering d_top in {1, 3, 5, 7} and boundaries including 0, u, 6u+2, u128::MAX.
        let exponents = [
            0u128,
            1,
            3,
            5,
            7,
            9,
            11,
            13,
            15,
            0x7000_0000_0000_0001,
            0x5000_0000_0000_0003,
            0x3000_0000_0000_0005,
            4965661367192848881u128,
            29793968203157093288u128,
            u128::MAX,
        ];
        for &exp in &exponents {
            let b = CircuitBuilder::new();
            let c = Context::new(&b);
            let base = Fp12::input(&c);
            let out = cyclotomic_exp_u128(&c, &base, exp);
            let trace = b.build();
            for val in [Fq12::ONE, prime, unit] {
                let mut w = trace.new_witness_filler();
                base.populate(&mut w, val);
                trace.populate_wire_witness(&mut w);
                let expected = val.pow([exp as u64, (exp >> 64) as u64]);
                assert_eq!(out.read(&w), expected, "exp={exp:#x}");
                if exp != 0 {
                    assert!(trace.satisfies(&w), "honest exp={exp:#x}");
                    let mut bad = w.clone();
                    bad[out.wires()[0]] ^= 1;
                    assert!(!trace.satisfies(&bad), "forged output exp={exp:#x}");
                }
            }
        }

        // Verify exp_neg_x specifically in-circuit and against arkworks.
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let base = Fp12::input(&c);
        let out = exp_neg_x(&c, &base);
        let trace = b.build();
        for val in [Fq12::ONE, prime, unit] {
            let mut w = trace.new_witness_filler();
            base.populate(&mut w, val);
            trace.populate_wire_witness(&mut w);
            let expected = val.pow([4965661367192848881u64]).cyclotomic_inverse().unwrap();
            assert_eq!(out.read(&w), expected);
            assert!(trace.satisfies(&w));
            let mut bad = w.clone();
            bad[out.wires()[0]] ^= 1;
            assert!(!trace.satisfies(&bad));
        }
    }
}
