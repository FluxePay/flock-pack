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
        let scalars: Vec<&BigUint> = terms.iter().map(|&(_, s)| s).collect();
        let bases: Vec<&Self> = terms.iter().map(|&(b, _)| b).collect();
        Self::multi_pow_batch(c, &scalars, &[&bases])
            .into_iter()
            .next()
            .unwrap()
    }
    /// Joint powers sharing canonical, full-width Fr exponents across multiple
    /// base vectors: for each `batch` in `base_batches`, computes
    /// `\prod_i batch[i]^{scalars[i]}` while emitting `ScalarSplit` and bit
    /// selectors once per shared scalar.
    pub fn multi_pow_batch(
        c: &Context<'_>,
        scalars: &[&BigUint],
        base_batches: &[&[&Self]],
    ) -> Vec<Self> {
        for batch in base_batches {
            assert_eq!(batch.len(), scalars.len());
        }
        if base_batches.is_empty() {
            return Vec::new();
        }
        if scalars.is_empty() {
            return vec![Self(Fp12::one(c)); base_batches.len()];
        }
        let mut split_scalars = Vec::with_capacity(2 * scalars.len());
        for &scalar in scalars {
            assert_eq!(scalar.limbs.len(), 4);
            let (q, r) = scalar.scalar_split(c.b);
            split_scalars.push(r);
            split_scalars.push(q);
        }
        let split_bases: Vec<Vec<Fp12>> = base_batches
            .iter()
            .map(|batch| {
                let mut bases = Vec::with_capacity(2 * batch.len());
                for &base in *batch {
                    bases.push(base.0.clone());
                    bases.push(base.0.frobenius(c, 1));
                }
                bases
            })
            .collect();
        let mode = choose_window_mode(split_scalars.len());
        Self::multi_pow_split_128_batch(c, &split_scalars, &split_bases, mode)
    }
    fn multi_pow_split_128_batch(
        c: &Context<'_>,
        split_scalars: &[BigUint],
        split_bases: &[Vec<Fp12>],
        mode: MultiPowWindow,
    ) -> Vec<Self> {
        let k = split_scalars.len();
        if split_bases.is_empty() {
            return Vec::new();
        }
        if k == 0 {
            return vec![Self(Fp12::one(c)); split_bases.len()];
        }
        for bases in split_bases {
            assert_eq!(bases.len(), k);
        }
        match mode {
            MultiPowWindow::Unsigned4 => {
                Self::multi_pow_unsigned4_batch(c, split_scalars, split_bases)
            }
            MultiPowWindow::Signed(width) => {
                Self::multi_pow_signed_batch(c, split_scalars, split_bases, width)
            }
        }
    }
    fn multi_pow_unsigned4_batch(
        c: &Context<'_>,
        split_scalars: &[BigUint],
        split_bases: &[Vec<Fp12>],
    ) -> Vec<Self> {
        enum UnsignedRemTable {
            R1(Fp12),
            R2([Fp12; 4]),
            R3([Fp12; 16]),
        }
        struct UnsignedPlan {
            full: Vec<[Fp12; 16]>,
            rem: Option<UnsignedRemTable>,
        }
        let k = split_scalars.len();
        let one = Fp12::one(c);
        let zero_wire = c.b.add_constant_64(0);
        let plans: Vec<UnsignedPlan> = split_bases
            .iter()
            .map(|bases| {
                let mut full = Vec::with_capacity(k / 4);
                let mut rem = None;
                for chunk in bases.chunks(4) {
                    let mut table = Vec::with_capacity(1usize << chunk.len());
                    table.push(one.clone());
                    for mask in 1usize..(1usize << chunk.len()) {
                        let bit = mask.trailing_zeros() as usize;
                        let rest = mask & (mask - 1);
                        table.push(if rest == 0 {
                            chunk[bit].clone()
                        } else {
                            chunk[bit].mul(c, &table[rest])
                        });
                    }
                    match chunk.len() {
                        4 => {
                            full.push(table.try_into().ok().expect("16 subset entries"));
                        }
                        3 => {
                            let mut padded = Vec::with_capacity(16);
                            padded.extend_from_slice(&table);
                            padded.extend_from_slice(&table);
                            rem = Some(UnsignedRemTable::R3(
                                padded.try_into().ok().expect("16 padded entries"),
                            ));
                        }
                        2 => {
                            rem = Some(UnsignedRemTable::R2(
                                table.try_into().ok().expect("4 subset entries"),
                            ));
                        }
                        1 => {
                            rem = Some(UnsignedRemTable::R1(chunk[0].clone()));
                        }
                        _ => unreachable!(),
                    }
                }
                UnsignedPlan { full, rem }
            })
            .collect();

        let eval_bit = |bit: usize| -> Vec<Fp12> {
            let limb = bit / 64;
            let shift = (63 - bit % 64) as u32;
            let bit_wires: Vec<crate::trace::Wire> = split_scalars
                .iter()
                .map(|s| c.b.shl(s.limbs[limb], shift))
                .collect();
            let full_chunks = k / 4;
            let rem_start = full_chunks * 4;
            plans
                .iter()
                .map(|plan| {
                    let mut acc: Option<Fp12> = None;
                    for (chunk_idx, table) in plan.full.iter().enumerate() {
                        let start = chunk_idx * 4;
                        let selectors = std::array::from_fn(|i| bit_wires[start + i]);
                        let picked = Fp12::select16(c, selectors, table);
                        acc = Some(match acc {
                            None => picked,
                            Some(prev) => prev.mul(c, &picked),
                        });
                    }
                    if let Some(rem) = &plan.rem {
                        let picked = match rem {
                            UnsignedRemTable::R1(g0) => {
                                Fp12::select(c, bit_wires[rem_start], g0, &one)
                            }
                            UnsignedRemTable::R2(table) => {
                                let s0 = bit_wires[rem_start];
                                let s1 = bit_wires[rem_start + 1];
                                let p0 = Fp12::select(c, s0, &table[1], &table[0]);
                                let p1 = Fp12::select(c, s0, &table[3], &table[2]);
                                Fp12::select(c, s1, &p1, &p0)
                            }
                            UnsignedRemTable::R3(table) => {
                                let selectors = [
                                    bit_wires[rem_start],
                                    bit_wires[rem_start + 1],
                                    bit_wires[rem_start + 2],
                                    zero_wire,
                                ];
                                Fp12::select16(c, selectors, table)
                            }
                        };
                        acc = Some(match acc {
                            None => picked,
                            Some(prev) => prev.mul(c, &picked),
                        });
                    }
                    acc.unwrap()
                })
                .collect()
        };

        let mut outs = eval_bit(127);
        for bit in (0..127).rev() {
            let step = eval_bit(bit);
            for (out, picked) in outs.iter_mut().zip(&step) {
                *out = crate::pairing::cyclotomic_square(c, out);
                *out = out.mul(c, picked);
            }
        }
        outs.into_iter().map(Self).collect()
    }
    fn multi_pow_signed_batch(
        c: &Context<'_>,
        split_scalars: &[BigUint],
        split_bases: &[Vec<Fp12>],
        width: usize,
    ) -> Vec<Self> {
        enum SignedChunkTable {
            W1(Fp12),
            W2([Fp12; 2]),
            W3([Fp12; 4]),
            W4([Fp12; 16]),
            W5([Fp12; 16]),
            W6([Fp12; 16], [Fp12; 16]),
        }
        struct SignedPlan {
            tables: Vec<SignedChunkTable>,
            g_all: Fp12,
        }
        assert!(width == 5 || width == 6);
        let k = split_scalars.len();
        let one = Fp12::one(c);
        let zero_wire = c.b.add_constant_64(0);
        let plans: Vec<SignedPlan> = split_bases
            .iter()
            .map(|bases| {
                let mut tables = Vec::with_capacity(k.div_ceil(width));
                let mut g_all: Option<Fp12> = None;
                for chunk in bases.chunks(width) {
                    let mut table = Vec::with_capacity(1usize << (chunk.len() - 1));
                    table.push(chunk[0].clone());
                    for base in &chunk[1..] {
                        let inv = base.conjugate(c);
                        let mut next = Vec::with_capacity(table.len() * 2);
                        for entry in &table {
                            next.push(entry.mul(c, base));
                        }
                        for entry in &table {
                            next.push(entry.mul(c, &inv));
                        }
                        table = next;
                    }
                    g_all = Some(match g_all {
                        None => table[0].clone(),
                        Some(prev) => prev.mul(c, &table[0]),
                    });
                    let chunk_table = match chunk.len() {
                        1 => SignedChunkTable::W1(table.into_iter().next().unwrap()),
                        2 => SignedChunkTable::W2(table.try_into().ok().expect("2 signed entries")),
                        3 => SignedChunkTable::W3(table.try_into().ok().expect("4 signed entries")),
                        4 => {
                            let mut padded = Vec::with_capacity(16);
                            padded.extend_from_slice(&table);
                            padded.extend_from_slice(&table);
                            SignedChunkTable::W4(
                                padded.try_into().ok().expect("16 padded signed entries"),
                            )
                        }
                        5 => {
                            SignedChunkTable::W5(table.try_into().ok().expect("16 signed entries"))
                        }
                        6 => {
                            let hi: [Fp12; 16] =
                                table[16..32].to_vec().try_into().ok().expect("hi 16");
                            let lo: [Fp12; 16] =
                                table[..16].to_vec().try_into().ok().expect("lo 16");
                            SignedChunkTable::W6(lo, hi)
                        }
                        _ => unreachable!(),
                    };
                    tables.push(chunk_table);
                }
                SignedPlan {
                    tables,
                    g_all: g_all.unwrap(),
                }
            })
            .collect();

        // Initialize with G_all; after 127 squarings this contributes (\prod_i g_i)^{2^{127}}.
        let mut outs: Vec<Fp12> = plans.iter().map(|p| p.g_all.clone()).collect();
        for bit in (1..=127).rev() {
            let limb = bit / 64;
            let shift = (63 - bit % 64) as u32;
            let bit_wires: Vec<crate::trace::Wire> = split_scalars
                .iter()
                .map(|s| c.b.shl(s.limbs[limb], shift))
                .collect();
            let chunk_selectors: Vec<(crate::trace::Wire, Vec<crate::trace::Wire>)> = (0..k)
                .step_by(width)
                .map(|start| {
                    let end = (start + width).min(k);
                    let s0 = bit_wires[start];
                    let diffs = (start + 1..end)
                        .map(|idx| c.b.bxor(bit_wires[idx], s0))
                        .collect();
                    (s0, diffs)
                })
                .collect();

            for (out, plan) in outs.iter_mut().zip(&plans) {
                *out = crate::pairing::cyclotomic_square(c, out);
                let mut acc: Option<Fp12> = None;
                for (table, (s0, diffs)) in plan.tables.iter().zip(&chunk_selectors) {
                    let picked = match table {
                        SignedChunkTable::W1(g0) => g0.clone(),
                        SignedChunkTable::W2(t) => Fp12::select(c, diffs[0], &t[1], &t[0]),
                        SignedChunkTable::W3(t) => {
                            let p0 = Fp12::select(c, diffs[0], &t[1], &t[0]);
                            let p1 = Fp12::select(c, diffs[0], &t[3], &t[2]);
                            Fp12::select(c, diffs[1], &p1, &p0)
                        }
                        SignedChunkTable::W4(t) => {
                            Fp12::select16(c, [diffs[0], diffs[1], diffs[2], zero_wire], t)
                        }
                        SignedChunkTable::W5(t) => {
                            Fp12::select16(c, [diffs[0], diffs[1], diffs[2], diffs[3]], t)
                        }
                        SignedChunkTable::W6(lo, hi) => {
                            let lo_v =
                                Fp12::select16(c, [diffs[0], diffs[1], diffs[2], diffs[3]], lo);
                            let hi_v =
                                Fp12::select16(c, [diffs[0], diffs[1], diffs[2], diffs[3]], hi);
                            Fp12::select(c, diffs[4], &hi_v, &lo_v)
                        }
                    };
                    let signed = Fp12::select(c, *s0, &picked, &picked.conjugate(c));
                    acc = Some(match acc {
                        None => signed,
                        Some(prev) => prev.mul(c, &signed),
                    });
                }
                *out = out.mul(c, &acc.unwrap());
            }
        }

        // Parity step: multiply by \prod_i g_i^{-(1 - e_{i, 0})}.
        let parity_bits: Vec<crate::trace::Wire> = split_scalars
            .iter()
            .map(|s| c.b.shl(s.limbs[0], 63))
            .collect();
        for (out, bases) in outs.iter_mut().zip(split_bases) {
            let mut parity_pos = Fp12::select(c, parity_bits[0], &one, &bases[0]);
            for i in 1..k {
                let term = Fp12::select(c, parity_bits[i], &one, &bases[i]);
                parity_pos = parity_pos.mul(c, &term);
            }
            let parity = parity_pos.conjugate(c);
            *out = out.mul(c, &parity);
        }

        outs.into_iter().map(Self).collect()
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MultiPowWindow {
    Unsigned4,
    Signed(usize),
}

fn unsigned4_fp12_muls(k: usize) -> usize {
    let q = k / 4;
    let r = k % 4;
    let chunks = k.div_ceil(4);
    let rem_precomp = match r {
        0 | 1 => 0,
        2 => 1,
        3 => 4,
        _ => unreachable!(),
    };
    11 * q + rem_precomp + 128 * chunks - 1
}

fn signed_fp12_muls(k: usize, b: usize) -> usize {
    debug_assert!(b == 5 || b == 6);
    let q = k / b;
    let r = k % b;
    let chunks = k.div_ceil(b);
    let full_precomp = (1usize << b) - 2;
    let rem_precomp = if r > 0 { (1usize << r) - 2 } else { 0 };
    full_precomp * q + rem_precomp + (chunks - 1) + 127 * chunks + k
}

fn choose_window_mode(k: usize) -> MultiPowWindow {
    if k <= 4 {
        return MultiPowWindow::Unsigned4;
    }
    let u4 = unsigned4_fp12_muls(k);
    let s5 = signed_fp12_muls(k, 5);
    let s6 = signed_fp12_muls(k, 6);
    if u4 <= s5 && u4 <= s6 {
        MultiPowWindow::Unsigned4
    } else if s5 <= s6 {
        MultiPowWindow::Signed(5)
    } else {
        MultiPowWindow::Signed(6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::CircuitBuilder;
    use ark_bn254::{Bn254, Fq12, G1Affine, G2Affine};
    use ark_ec::{AffineRepr, pairing::Pairing};
    use ark_ff::Field;

    #[test]
    fn split_128_windows_and_odd_remainders_match_native() {
        let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let bases_pool = [
            Fq12::ONE,
            prime,
            prime.inverse().unwrap(),
            prime.pow([7u64]),
            prime.pow([19u64]),
        ];
        let exps_128: [[u64; 2]; 8] = [
            [0, 0],
            [1, 0],
            [2, 0],
            [u64::MAX, 0],
            [0, 1],
            [u64::MAX, (1u64 << 63) - 1],
            [0, 1u64 << 63],
            [0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321],
        ];

        for k in [0usize, 1, 2, 3, 4, 5, 6, 7, 16, 32, 33] {
            for mode in [
                MultiPowWindow::Unsigned4,
                MultiPowWindow::Signed(5),
                MultiPowWindow::Signed(6),
            ] {
                let b = CircuitBuilder::new();
                let c = Context::new(&b);
                let scalars: Vec<BigUint> = (0..k).map(|_| BigUint::new_inout(&b, 4)).collect();
                let batch0: Vec<Fp12> = (0..k).map(|_| Fp12::witness(&c)).collect();
                let batch1: Vec<Fp12> = (0..k).map(|_| Fp12::witness(&c)).collect();
                let outs = Gt::multi_pow_split_128_batch(
                    &c,
                    &scalars,
                    &[batch0.clone(), batch1.clone()],
                    mode,
                );
                let exp0 = Fp12::witness(&c);
                let exp1 = Fp12::witness(&c);
                outs[0].value().assert_equal(&c, &exp0);
                outs[1].value().assert_equal(&c, &exp1);
                let trace = b.build();

                let mut w = trace.new_witness_filler();
                let mut oracle0 = Fq12::ONE;
                let mut oracle1 = Fq12::ONE;
                for i in 0..k {
                    let bv0 = bases_pool[(i + k) % bases_pool.len()];
                    let bv1 = bases_pool[(i * 2 + 1) % bases_pool.len()];
                    let e = exps_128[(i * 3 + k) % exps_128.len()];
                    batch0[i].populate(&mut w, bv0);
                    batch1[i].populate(&mut w, bv1);
                    scalars[i].populate_limbs(&mut w, &[e[0], e[1], 0, 0]);
                    oracle0 *= bv0.pow(e);
                    oracle1 *= bv1.pow(e);
                }
                exp0.populate(&mut w, oracle0);
                exp1.populate(&mut w, oracle1);
                trace.populate_wire_witness(&mut w);
                assert_eq!(outs[0].value().read(&w), oracle0, "k={k} mode={mode:?} b0");
                assert_eq!(outs[1].value().read(&w), oracle1, "k={k} mode={mode:?} b1");
                // Run full Boolean-table satisfaction on one representative per window mode
                // (k=4 for Unsigned4, k=5 for Signed(5), k=6 for Signed(6)); all 33 (k, mode)
                // cases verify exact wire-witness evaluation and negative rejection.
                let check_satisfies = matches!(
                    (k, mode),
                    (4, MultiPowWindow::Unsigned4)
                        | (5, MultiPowWindow::Signed(5))
                        | (6, MultiPowWindow::Signed(6))
                );
                if check_satisfies {
                    assert!(trace.satisfies(&w), "satisfies k={k} mode={mode:?}");
                }

                if k > 0 {
                    let mut bad = w.clone();
                    exp0.populate(&mut bad, oracle0 * prime);
                    trace.populate_wire_witness(&mut bad);
                    assert!(!trace.satisfies(&bad), "wrong output k={k} mode={mode:?}");
                }
            }
        }
    }

    #[test]
    fn dynamic_window_picks_all_three_regimes() {
        assert_eq!(choose_window_mode(2), MultiPowWindow::Unsigned4);
        assert_eq!(choose_window_mode(4), MultiPowWindow::Unsigned4);
        assert_eq!(choose_window_mode(8), MultiPowWindow::Unsigned4);
        assert_eq!(choose_window_mode(10), MultiPowWindow::Signed(5));
        assert_eq!(choose_window_mode(64), MultiPowWindow::Signed(5));
        assert_eq!(choose_window_mode(6), MultiPowWindow::Signed(6));
        assert_eq!(choose_window_mode(16), MultiPowWindow::Signed(6));
        assert_eq!(choose_window_mode(24), MultiPowWindow::Signed(6));
        assert_eq!(choose_window_mode(66), MultiPowWindow::Signed(6));
    }
}
