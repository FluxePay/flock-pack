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
    /// Joint power of checked bases with canonical, full-width Fr exponents:
    /// computes \prod_i base_i^{scalar_i}.
    pub fn multi_pow(c: &Context<'_>, terms: &[(&Self, &BigUint)]) -> Self {
        if terms.is_empty() {
            return Self(Fp12::one(c));
        }
        let mut bases = Vec::with_capacity(2 * terms.len());
        let mut scalars = Vec::with_capacity(2 * terms.len());
        for &(base, scalar) in terms {
            assert_eq!(scalar.limbs.len(), 4);
            let (q, r) = scalar.scalar_split(c.b);
            bases.push(base.0.clone());
            scalars.push(r);
            bases.push(base.0.frobenius(c, 1));
            scalars.push(q);
        }
        let mut group_tables: Vec<[Fp12; 16]> = Vec::with_capacity(bases.len() / 4);
        let mut group_scalars: Vec<[usize; 4]> = Vec::with_capacity(bases.len() / 4);
        let mut rem_table: Option<[Fp12; 4]> = None;
        let mut rem_scalars: Option<[usize; 2]> = None;

        for (chunk_idx, chunk) in bases.chunks(4).enumerate() {
            let start = chunk_idx * 4;
            if chunk.len() == 4 {
                let mut table = Vec::with_capacity(16);
                table.push(Fp12::one(c));
                for mask in 1usize..16 {
                    let bit = mask.trailing_zeros() as usize;
                    let rest = mask & (mask - 1);
                    table.push(if rest == 0 {
                        chunk[bit].clone()
                    } else {
                        chunk[bit].mul(c, &table[rest])
                    });
                }
                group_tables.push(table.try_into().ok().expect("16 subset entries"));
                group_scalars.push([start, start + 1, start + 2, start + 3]);
            } else {
                // Each input pair yields two bases, so any remainder has length 2.
                debug_assert_eq!(chunk.len(), 2);
                let table = [
                    Fp12::one(c),
                    chunk[0].clone(),
                    chunk[1].clone(),
                    chunk[0].mul(c, &chunk[1]),
                ];
                rem_table = Some(table);
                rem_scalars = Some([start, start + 1]);
            }
        }

        let lookup_bit = |bit: usize| -> Fp12 {
            let limb = bit / 64;
            let shift = (63 - bit % 64) as u32;
            let mut acc: Option<Fp12> = None;
            for (table, idxs) in group_tables.iter().zip(&group_scalars) {
                let selectors =
                    std::array::from_fn(|i| c.b.shl(scalars[idxs[i]].limbs[limb], shift));
                let picked = Fp12::select16(c, selectors, table);
                acc = Some(match acc {
                    None => picked,
                    Some(prev) => prev.mul(c, &picked),
                });
            }
            if let (Some(table), Some(idxs)) = (&rem_table, &rem_scalars) {
                let s0 = c.b.shl(scalars[idxs[0]].limbs[limb], shift);
                let s1 = c.b.shl(scalars[idxs[1]].limbs[limb], shift);
                let p0 = Fp12::select(c, s0, &table[1], &table[0]);
                let p1 = Fp12::select(c, s0, &table[3], &table[2]);
                let picked = Fp12::select(c, s1, &p1, &p0);
                acc = Some(match acc {
                    None => picked,
                    Some(prev) => prev.mul(c, &picked),
                });
            }
            acc.unwrap()
        };

        let mut out = lookup_bit(127);
        for bit in (0..127).rev() {
            out = crate::pairing::cyclotomic_square(c, &out);
            out = out.mul(c, &lookup_bit(bit));
        }
        Self(out)
    }
    /// Joint power of checked bases with two canonical, full-width Fr exponents.
    pub fn pow_product2(c: &Context<'_>, l: &Self, a: &BigUint, r: &Self, b: &BigUint) -> Self {
        Self::multi_pow(c, &[(l, a), (r, b)])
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
