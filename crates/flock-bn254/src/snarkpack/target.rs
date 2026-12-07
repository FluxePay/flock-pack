//! Prime-order target-group values with constrained admission.
use crate::{
    SCALAR_MODULUS,
    extension::{Context, Element, Fp12},
    trace::{BigUint, PrimeField},
};

/// Canonical, nonzero r-torsion. The underlying tower value cannot construct this type directly.
#[derive(Clone)]
pub struct Gt(Fp12);
impl Gt {
    /// Enforce T^(q⁴−q²+1) = 1 and T^(t+q−q²+q³) = 1, where t = 6u+2.
    /// The two exponents have gcd r, so admission is exactly r-torsion.
    /// The first equation and nonzero check make conjugation inversion and
    /// Granger–Scott squaring valid; identity remains admissible.
    pub fn checked(c: &Context<'_>, value: &Fp12) -> Self {
        for limbs in value.wires().chunks_exact(4) {
            c.f.assert_canonical(
                c.b,
                &BigUint {
                    limbs: limbs.to_vec(),
                },
            );
        }
        c.b.assert_eq("GT nonzero", value.is_zero(c), c.b.add_constant(0));
        let frobenius2 = value.frobenius(c, 2);
        value
            .frobenius(c, 4)
            .mul(c, value)
            .assert_equal(c, &frobenius2);
        let inverse = value.conjugate(c);
        let mut d = 29793968203157093288u128;
        let mut digits = Vec::new();
        while d != 0 {
            let digit = if d & 1 == 0 { 0 } else { 2 - (d % 4) as i8 };
            digits.push(digit);
            d = if digit < 0 {
                (d + 1) / 2
            } else {
                (d - digit as u128) / 2
            };
        }
        let mut power = value.clone();
        for &digit in digits[..digits.len() - 1].iter().rev() {
            power = crate::pairing::cyclotomic_square(c, &power);
            if digit != 0 {
                power = power.mul(c, if digit > 0 { value } else { &inverse });
            }
        }
        power
            .mul(c, &value.frobenius(c, 1))
            .mul(c, &frobenius2.conjugate(c))
            .mul(c, &value.frobenius(c, 3))
            .assert_equal(c, &Fp12::one(c));
        Self(value.clone())
    }
    pub fn value(&self) -> &Fp12 {
        &self.0
    }
    pub fn mul(&self, c: &Context<'_>, rhs: &Self) -> Self {
        Self(self.0.mul(c, &rhs.0))
    }
    /// Joint power of checked bases with two canonical, full-width Fr exponents.
    pub fn pow_product2(c: &Context<'_>, l: &Self, a: &BigUint, r: &Self, b: &BigUint) -> Self {
        let (aq, ar) = a.scalar_split(c.b);
        let (bq, br) = b.scalar_split(c.b);
        let scalars = [&ar, &aq, &br, &bq];
        let bases = [l.0.clone(), l.0.frobenius(c, 1), r.0.clone(), r.0.frobenius(c, 1)];
        // Subset mask uses one bit for each base in the same order as scalars.
        let mut table = vec![Fp12::one(c)];
        for mask in 1usize..16 {
            let bit = mask.trailing_zeros() as usize;
            let rest = mask & (mask - 1);
            table.push(if rest == 0 { bases[bit].clone() }
                else { bases[bit].mul(c, &table[rest]) });
        }
        let table: [Fp12; 16] = table.try_into().ok().expect("16 subset entries");
        let lookup = |bit: usize| {
            let selectors = std::array::from_fn(|i| {
                c.b.shl(scalars[i].limbs[bit / 64], (63 - bit % 64) as u32)
            });
            Fp12::select16(c, selectors, &table)
        };
        let mut out = lookup(127);
        for bit in (0..127).rev() {
            out = crate::pairing::cyclotomic_square(c, &out);
            out = out.mul(c, &lookup(bit));
        }
        Self(out)
    }
    /// Exponent uses all 254 bits of a canonical Fr, including zero.
    pub fn pow(&self, c: &Context<'_>, scalar: &BigUint) -> Self {
        assert_eq!(scalar.limbs.len(), 4);
        PrimeField::new(c.b, SCALAR_MODULUS).assert_canonical(c.b, scalar);
        // Fixed four-bit windows; table entries are derived subgroup values.
        let mut table = vec![Fp12::one(c), self.0.clone()];
        for i in 2..16 {
            table.push(if i % 2 == 0 {
                crate::pairing::cyclotomic_square(c, &table[i / 2])
            } else {
                table[i - 1].mul(c, &self.0)
            });
        }
        let full_table: [Fp12; 16] = table.clone().try_into().ok().expect("16 window entries");
        let lookup = |start: usize, width: usize| {
            if width == 4 {
                let selectors = std::array::from_fn(|offset| {
                    let bit = start + offset;
                    c.b.shl(scalar.limbs[bit / 64], (63 - bit % 64) as u32)
                });
                return Fp12::select16(c, selectors, &full_table);
            }
            let mut entries = table[..1 << width].to_vec();
            for bit in start..start + width {
                let select = c.b.shl(scalar.limbs[bit / 64], (63 - bit % 64) as u32);
                entries = entries
                    .chunks_exact(2)
                    .map(|p| Fp12::select(c, select, &p[1], &p[0]))
                    .collect();
            }
            entries[0].clone()
        };
        let mut out = lookup(252, 2);
        for start in (0..252).step_by(4).rev() {
            for _ in 0..4 {
                out = crate::pairing::cyclotomic_square(c, &out);
            }
            out = out.mul(c, &lookup(start, 4));
        }
        Self(out)
    }
}
