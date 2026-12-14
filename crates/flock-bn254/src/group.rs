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
    pub fn select16(c: &Context<'_>, selectors: [Wire; 4], entries: &[Self; 16]) -> Self {
        Self {
            x: E::select16(c, selectors, &std::array::from_fn(|i| entries[i].x.clone())),
            y: E::select16(c, selectors, &std::array::from_fn(|i| entries[i].y.clone())),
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
    /// Total point doubling, mapping infinity and 2-torsion points (`y == 0`) to infinity.
    pub fn double(&self, c: &Context<'_>) -> Self {
        let y_zero = self.y.is_zero(c);
        let safe = E::select(c, y_zero, &E::one(c), &self.y.double(c));
        let slope = self.x.square(c).triple(c).mul(c, &safe.inverse(c));
        let x = slope.square(c).sub(c, &self.x.double(c));
        let y = slope.mul(c, &self.x.sub(c, &x)).sub(c, &self.y);
        Self::select(c, y_zero, &Self::infinity(c), &Self { x, y })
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
        assert_eq!(scalar.limbs.len(), 4);
        PrimeField::new(c.b, SCALAR_MODULUS).assert_canonical(c.b, scalar);
        let mut table = Vec::with_capacity(16);
        table.push(Self::infinity(c));
        table.push(self.clone());
        for i in 2..16 {
            table.push(if i % 2 == 0 {
                table[i / 2].double(c)
            } else {
                table[i - 1].add(c, self)
            });
        }
        let full_table: [Self; 16] = table.try_into().ok().expect("16 window entries");
        let lookup = |start: usize, width: usize| {
            if width == 4 {
                let selectors = std::array::from_fn(|offset| {
                    let bit = start + offset;
                    c.b.shl(scalar.limbs[bit / 64], (63 - bit % 64) as u32)
                });
                return Self::select16(c, selectors, &full_table);
            }
            let mut entries = full_table[..1 << width].to_vec();
            for bit in start..start + width {
                let selector = c.b.shl(scalar.limbs[bit / 64], (63 - bit % 64) as u32);
                entries = entries
                    .chunks_exact(2)
                    .map(|p| Self::select(c, selector, &p[1], &p[0]))
                    .collect();
            }
            entries[0].clone()
        };
        let mut out = lookup(252, 2);
        for start in (0..252).step_by(4).rev() {
            for _ in 0..4 {
                out = out.double(c);
            }
            out = out.add(c, &lookup(start, 4));
        }
        out
    }
    /// Exact 254-bit multi-scalar multiplication: computes \sum_i [scalar_i] base_i.
    pub fn multi_scalar_mul(c: &Context<'_>, bases: &[Self], scalars: &[BigUint]) -> Self {
        assert_eq!(bases.len(), scalars.len());
        let f = PrimeField::new(c.b, SCALAR_MODULUS);
        for s in scalars {
            assert_eq!(s.limbs.len(), 4);
            f.assert_canonical(c.b, s);
        }
        if bases.is_empty() {
            return Self::infinity(c);
        }
        if bases.len() == 1 {
            return bases[0].mul_scalar(c, &scalars[0]);
        }
        let mut group_tables: Vec<[Self; 16]> = Vec::with_capacity(bases.len() / 4);
        let mut group_scalars: Vec<[usize; 4]> = Vec::with_capacity(bases.len() / 4);
        let mut rem_table: Vec<Self> = Vec::new();
        let mut rem_scalars: Vec<usize> = Vec::new();

        for (chunk_idx, chunk) in bases.chunks(4).enumerate() {
            let start = chunk_idx * 4;
            let len = chunk.len();
            let mut table = Vec::with_capacity(1 << len);
            table.push(Self::infinity(c));
            for mask in 1usize..1 << len {
                let bit = mask.trailing_zeros() as usize;
                let rest = mask & (mask - 1);
                table.push(if rest == 0 {
                    chunk[bit].clone()
                } else {
                    chunk[bit].add(c, &table[rest])
                });
            }
            if len == 4 {
                group_tables.push(table.try_into().ok().expect("16 subset entries"));
                group_scalars.push([start, start + 1, start + 2, start + 3]);
            } else {
                rem_table = table;
                rem_scalars = (start..start + len).collect();
            }
        }

        let lookup_bit = |bit: usize| -> Self {
            let limb = bit / 64;
            let shift = (63 - bit % 64) as u32;
            let mut acc: Option<Self> = None;
            for (table, idxs) in group_tables.iter().zip(&group_scalars) {
                let selectors =
                    std::array::from_fn(|i| c.b.shl(scalars[idxs[i]].limbs[limb], shift));
                let picked = Self::select16(c, selectors, table);
                acc = Some(match acc {
                    None => picked,
                    Some(prev) => prev.add(c, &picked),
                });
            }
            if !rem_scalars.is_empty() {
                let mut entries = rem_table.clone();
                for &idx in &rem_scalars {
                    let selector = c.b.shl(scalars[idx].limbs[limb], shift);
                    entries = entries
                        .chunks_exact(2)
                        .map(|p| Self::select(c, selector, &p[1], &p[0]))
                        .collect();
                }
                let picked = entries.into_iter().next().unwrap();
                acc = Some(match acc {
                    None => picked,
                    Some(prev) => prev.add(c, &picked),
                });
            }
            acc.unwrap()
        };

        let mut out = lookup_bit(253);
        for bit in (0..253).rev() {
            out = out.double(c).add(c, &lookup_bit(bit));
        }
        out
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
            if width == 4 {
                let selectors = std::array::from_fn(|offset| {
                    let bit = start + offset;
                    base.double_in_place();
                    c.b.shl(scalar.limbs[bit / 64], (63 - bit % 64) as u32)
                });
                let entries: [Self; 16] = points.try_into().ok().expect("16 window entries");
                acc = acc.add(c, &Self::select16(c, selectors, &entries));
            } else {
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
        }
        acc
    }
    /// Fixed bases are constants; every scalar bit remains a circuit wire.
    /// Computes `\sum_j [scalars[j]] bases[j]` with zero in-circuit `Point::double`s.
    pub fn fixed_multi_msm(c: &Context<'_>, bases: &[G1Affine], scalars: &[BigUint]) -> Self {
        assert_eq!(bases.len(), scalars.len());
        let f = PrimeField::new(c.b, SCALAR_MODULUS);
        for s in scalars {
            assert_eq!(s.limbs.len(), 4);
            f.assert_canonical(c.b, s);
        }
        let active: Vec<(G1Affine, &BigUint)> = bases
            .iter()
            .copied()
            .zip(scalars.iter())
            .filter(|(b, _)| !b.infinity)
            .collect();
        if active.is_empty() {
            return Self::infinity(c);
        }
        if active.len() == 1 {
            return Self::fixed_msm(c, active[0].1, G1Affine::identity(), active[0].0);
        }
        let mut acc: Option<Self> = None;
        let mut pair_bases = active.chunks_exact(2);
        for pair in &mut pair_bases {
            let (b0_init, s0) = pair[0];
            let (b1_init, s1) = pair[1];
            let mut b0 = b0_init.into_group();
            let mut b1 = b1_init.into_group();
            for start in (0..254).step_by(2) {
                let b0_2 = b0 + b0;
                let b0_m = [ark_bn254::G1Projective::ZERO, b0, b0_2, b0_2 + b0];
                let b1_2 = b1 + b1;
                let b1_m = [ark_bn254::G1Projective::ZERO, b1, b1_2, b1_2 + b1];
                let mut proj = Vec::with_capacity(16);
                for d1 in 0..4 {
                    for d0 in 0..4 {
                        proj.push(b0_m[d0] + b1_m[d1]);
                    }
                }
                let affine = ark_bn254::G1Projective::normalize_batch(&proj);
                let entries: [Self; 16] = std::array::from_fn(|i| Self::from_native(c, affine[i]));
                let selectors = [
                    c.b.shl(s0.limbs[start / 64], (63 - start % 64) as u32),
                    c.b.shl(s0.limbs[(start + 1) / 64], (63 - (start + 1) % 64) as u32),
                    c.b.shl(s1.limbs[start / 64], (63 - start % 64) as u32),
                    c.b.shl(s1.limbs[(start + 1) / 64], (63 - (start + 1) % 64) as u32),
                ];
                let picked = Self::select16(c, selectors, &entries);
                acc = Some(match acc {
                    None => picked,
                    Some(prev) => prev.add(c, &picked),
                });
                b0 = b0_2.double();
                b1 = b1_2.double();
            }
        }
        if let Some(rem) = pair_bases.remainder().first() {
            let single = Self::fixed_msm(c, rem.1, G1Affine::identity(), rem.0);
            acc = Some(match acc {
                None => single,
                Some(prev) => prev.add(c, &single),
            });
        }
        acc.unwrap()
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
            if width == 4 {
                let selectors = std::array::from_fn(|offset| {
                    let bit = start + offset;
                    base.double_in_place();
                    c.b.shl(scalar.limbs[bit / 64], (63 - bit % 64) as u32)
                });
                let entries: [Self; 16] = points.try_into().ok().expect("16 window entries");
                acc = acc.add(c, &Self::select16(c, selectors, &entries));
            } else {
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
    /// BN254 G2 subgroup criterion, including infinity (Dai–Lin–Zhao–Zhou, eprint 2022/348):
    /// [u+1]Q + psi([u]Q) + psi²([u]Q) = psi³([2u]Q) for the seed u.
    /// On the twist psi² − t·psi + q = 0, so left minus right is a·psi + b with q ∤ b and
    /// gcd(b² + abt + a²q, #E'(Fq2)) = r: its kernel in E'(Fq2) is exactly the order-r
    /// subgroup, on which psi acts as [q mod r] = [6u²].
    pub fn assert_g2(&self, c: &Context<'_>) {
        self.assert_curve(c, g2::Config::COEFF_B);
        let u = self.mul_constant(c, Config::X);
        let psi_u = u.psi(c);
        let lhs = u.add(c, self).add(c, &psi_u).add(c, &psi_u.psi(c));
        let rhs = u.add(c, &u).psi(c).psi(c).psi(c);
        lhs.x.assert_equal(c, &rhs.x);
        lhs.y.assert_equal(c, &rhs.y);
    }
    pub fn from_native(c: &Context<'_>, p: ark_bn254::G2Affine) -> Self {
        if p.infinity {
            Self::infinity(c)
        } else {
            Self::constant(c, p.x, p.y)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{CircuitBuilder, OpKind};
    use ark_bn254::Fr;
    use ark_ff::{Field, PrimeField as _};

    #[test]
    fn fixed_multi_msm_matches_native_across_lengths_and_infinities() {
        let g = G1Affine::generator();
        let pool = [
            g,
            -g,
            (g * Fr::from(7u64)).into_affine(),
            G1Affine::identity(),
            (g * Fr::from(19u64)).into_affine(),
            (g * Fr::from(37u64)).into_affine(),
        ];
        let scalar_pool = [
            Fr::ZERO,
            Fr::ONE,
            -Fr::ONE,
            Fr::from(0x1234_5678_9abc_def0u64),
            Fr::from(1u64 << 63),
            Fr::from(19u64),
        ];

        for len in [0usize, 1, 2, 3, 4, 5] {
            let b = CircuitBuilder::new();
            let c = Context::new(&b);
            let bases: Vec<G1Affine> = (0..len).map(|i| pool[i % pool.len()]).collect();
            let scalars: Vec<BigUint> = (0..len).map(|_| BigUint::new_inout(&b, 4)).collect();
            let out = Point::fixed_multi_msm(&c, &bases, &scalars);
            let trace = b.build();

            let mut w = trace.new_witness_filler();
            let mut expected = ark_bn254::G1Projective::ZERO;
            for i in 0..len {
                let s = scalar_pool[(i + len) % scalar_pool.len()];
                scalars[i].populate_limbs(&mut w, &s.into_bigint().0);
                expected += &(bases[i] * s);
            }
            trace.populate_wire_witness(&mut w);
            let expected = expected.into_affine();
            let encoded = if expected.infinity {
                (Fq::ZERO, Fq::ZERO)
            } else {
                (expected.x, expected.y)
            };
            assert_eq!(out.read(&w), encoded, "len={len}");
            assert!(trace.satisfies(&w), "len={len}");

            let inverses = trace
                .ops
                .iter()
                .filter(|op| op.kind == OpKind::InverseFq)
                .count();
            assert!(
                inverses <= 64 * len,
                "len={len} inverses={inverses} > {}",
                64 * len
            );

            if len > 0 {
                let mut bad = w.clone();
                scalars[len - 1].populate_limbs(&mut bad, &SCALAR_MODULUS);
                trace.populate_wire_witness(&mut bad);
                assert!(!trace.satisfies(&bad), "len={len} alias accepted");
            }
        }

        // All-infinity bases still enforce canonical scalars.
        let b = CircuitBuilder::new();
        let c = Context::new(&b);
        let bases = vec![G1Affine::identity(); 3];
        let scalars: Vec<BigUint> = (0..3).map(|_| BigUint::new_inout(&b, 4)).collect();
        let out = Point::fixed_multi_msm(&c, &bases, &scalars);
        let trace = b.build();
        let mut w = trace.new_witness_filler();
        for s in &scalars {
            s.populate_limbs(&mut w, &Fr::from(5u64).into_bigint().0);
        }
        trace.populate_wire_witness(&mut w);
        assert_eq!(out.read(&w), (Fq::ZERO, Fq::ZERO));
        assert!(trace.satisfies(&w));
        scalars[1].populate_limbs(&mut w, &SCALAR_MODULUS);
        trace.populate_wire_witness(&mut w);
        assert!(!trace.satisfies(&w));
    }
}
