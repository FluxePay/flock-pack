use crate::bn254::{
    batch_invert_fq, fq2_mul, fq2_mul_by_fp, fq2_neg, fq_add, fq_double, fq_mul, fq_neg, fq_square,
    fq_sub, g1_add_mixed_in_place, g1_batch_normalize, g1_double_in_place, g2_add_mixed_in_place,
    g2_batch_normalize, g2_double_in_place,
};
use ark_bn254::{Config as Bn254Config, Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{bn::BnConfig, AffineRepr};
use ark_ff::{MontFp, One, PrimeField, Zero};
use rayon::prelude::*;

/// BN254 curve seed `u = 4965661367192848881`.
const U: u128 = 4_965_661_367_192_848_881;

/// Primitive cube root of unity in `Fq`: `beta^3 = 1`, `beta != 1`.
/// Satisfies `phi(x, y) = (beta * x, y) = [lambda] * (x, y)` on `G1`
/// and `psi^2(x, y) = (beta * x, -y)` on `G2`.
pub(crate) const BETA: Fq =
    MontFp!("21888242871839275220042445260109153167277707414472061641714758635765020556616");

/// `beta^2 = -1 - beta` in `Fq`.
const BETA_SQ: Fq = MontFp!("2203960485148121921418603742825762020974279258880205651966");

/// `(beta - 1)^(-1)` in `Fq`, used for batch-affine `P - phi(P)` on `G1`.
const BETA_MINUS_ONE_INV: Fq =
    MontFp!("734653495049373973806201247608587340324759752960068550655");

// G1 2D GLV lattice basis:
//   v1 = (G1_C0, -G1_C1),  v2 = (G1_C1, G1_C2),  det = G1_C0*G1_C2 + G1_C1^2 = r.
const G1_C0: u128 = 0x6f4d_8248_eeb8_59fc_8211_bbeb_7d4f_1128; // 6u^2 + 2u
const G1_C1: u128 = 0x89d3_2568_94d2_13e3; // 2u + 1
const G1_C2: u128 = 0x6f4d_8248_eeb8_59fd_0be4_e154_1221_250b; // 6u^2 + 4u + 1

// Rounded Babai multipliers `round(v * 2^256 / r)` for G1 2D GLV.
const G1_G1: [u64; 3] = [0x5398_fd03_00ff_6565, 0x4cce_f014_a773_d2d2, 0x2];
const G1_G2: [u64; 3] = [0xd91d_232e_c7e0_b3d7, 0x2, 0x0];

// G2 4D Frobenius GLV unimodular lattice basis (det = +-r):
//   B[0] = [2u + 1,  0,      2u,       1]
//   B[1] = [2u,      u + 1, -u,        u]
//   B[2] = [u + 1,   u,      u,     -2u]
//   B[3] = [2u + 1, -u,     -(u + 1), -u]
// Stored as signed `i128` entries (all magnitudes <= 2u + 1 < 2^64).
const G2_BASIS: [[i128; 4]; 4] = [
    [(2 * U + 1) as i128, 0, (2 * U) as i128, 1],
    [(2 * U) as i128, (U + 1) as i128, -(U as i128), U as i128],
    [(U + 1) as i128, U as i128, U as i128, -((2 * U) as i128)],
    [
        (2 * U + 1) as i128,
        -(U as i128),
        -((U + 1) as i128),
        -(U as i128),
    ],
];

// Rounded Babai multipliers `round(row0(B^-1)_i * 2^256)` for G2 4D GLV (all positive, <= 192 bits).
const G2_G: [[u64; 3]; 4] = [
    [
        0x2dff_2915_32e4_2728,
        0x55b4_ca7b_a3e5_577f,
        0x9e80_318a_b0d9_2b95,
    ],
    [
        0x46f4_bda9_95d5_1bb1,
        0x08e5_da66_fc71_84ae,
        0x9e80_318a_b0d9_2b93,
    ],
    [0xd91d_232e_c7e0_b3d7, 0x2, 0x0],
    [
        0xc170_977d_cef3_cd3f,
        0x55b4_ca7b_a3e5_577d,
        0x9e80_318a_b0d9_2b95,
    ],
];

/// Zero-allocation fixed-width Babai rounding: returns the low 128 bits of
/// `(k * g + 2^255) >> 256` for 254-bit `k` and <= 192-bit `g`.
#[inline(always)]
fn mul_4x3_round_shift_256(k: [u64; 4], g: [u64; 3]) -> u128 {
    let mut prod = [0u64; 7];
    // Add 2^255 (bit 63 of limb 3) before multiplying for round-to-nearest.
    prod[3] = 1u64 << 63;

    for i in 0..4 {
        let ki = k[i] as u128;
        let mut carry = 0u128;
        for j in 0..3 {
            let acc = ki * (g[j] as u128) + (prod[i + j] as u128) + carry;
            prod[i + j] = acc as u64;
            carry = acc >> 64;
        }
        // Propagate carry upward.
        let mut idx = i + 3;
        while carry != 0 {
            let acc = (prod[idx] as u128) + carry;
            prod[idx] = acc as u64;
            carry = acc >> 64;
            idx += 1;
        }
    }
    (prod[4] as u128) | ((prod[5] as u128) << 64)
}

// ============================================================================
// G1 2D GLV (JSF + free P + phi(P) + batch-affine P - phi(P))
// ============================================================================

/// Pre-decomposed BN254 scalar for 2D GLV multiplication on `G1` using Joint Sparse Form.
/// Each column stores `(d1, d2) in {-1, 0, +1}^2` encoded as `0..=8` with `4 = (0, 0)`.
#[derive(Clone, Copy)]
pub(crate) struct G1GlvDecomp {
    /// Encoded JSF digits from LSB to MSB: `(d1 + 1) * 3 + (d2 + 1)`.
    digits: [u8; 130],
    len: usize,
    is_one: bool,
}

impl G1GlvDecomp {
    /// Decomposes `s` into `(k1, k2)` with `k1 + k2 * lambda = s (mod r)` and `|k1|, |k2| < 2^127`,
    /// then encodes the Joint Sparse Form once for reuse across any number of `G1` points.
    pub(crate) fn from_scalar(s: &Fr) -> Self {
        if s.is_zero() {
            return Self {
                digits: [4; 130],
                len: 0,
                is_one: false,
            };
        }
        if s.is_one() {
            return Self {
                digits: [4; 130],
                len: 0,
                is_one: true,
            };
        }

        let limbs = s.into_bigint().0;
        let k_lo = (limbs[0] as u128) | ((limbs[1] as u128) << 64);
        let b1 = mul_4x3_round_shift_256(limbs, G1_G1);
        let b2 = mul_4x3_round_shift_256(limbs, G1_G2);

        // Exact signed values fit strictly in i128 (|k1|, |k2| < 2^127), so mod 2^128 is exact.
        let k1 = k_lo
            .wrapping_sub(b1.wrapping_mul(G1_C0))
            .wrapping_sub(b2.wrapping_mul(G1_C1)) as i128;
        let k2 = b1.wrapping_mul(G1_C1).wrapping_sub(b2.wrapping_mul(G1_C2)) as i128;

        let s1: i8 = if k1 < 0 { -1 } else { 1 };
        let s2: i8 = if k2 < 0 { -1 } else { 1 };
        let mut m0 = k1.unsigned_abs();
        let mut m1 = k2.unsigned_abs();

        let mut digits = [4u8; 130];
        let mut len = 0usize;
        while m0 != 0 || m1 != 0 {
            let u0: i8 = if (m0 & 1) == 0 {
                0
            } else {
                let mut u = if (m0 & 3) == 1 { 1i8 } else { -1i8 };
                if ((m0 & 7) == 3 || (m0 & 7) == 5) && (m1 & 3) == 2 {
                    u = -u;
                }
                u
            };
            let u1: i8 = if (m1 & 1) == 0 {
                0
            } else {
                let mut u = if (m1 & 3) == 1 { 1i8 } else { -1i8 };
                if ((m1 & 7) == 3 || (m1 & 7) == 5) && (m0 & 3) == 2 {
                    u = -u;
                }
                u
            };
            let d1 = u0 * s1;
            let d2 = u1 * s2;
            digits[len] = ((d1 + 1) * 3 + (d2 + 1)) as u8;
            len += 1;

            m0 = (m0 as i128 - u0 as i128) as u128 >> 1;
            m1 = (m1 as i128 - u1 as i128) as u128 >> 1;
        }

        Self {
            digits,
            len,
            is_one: false,
        }
    }

    /// Evaluates `[s]P` given precomputed affine `p_minus_phi = P - phi(P)`.
    #[inline]
    fn mul_with_p_minus_phi(&self, p: G1Affine, p_minus_phi: G1Affine) -> G1Projective {
        if p.infinity || (!self.is_one && self.len == 0) {
            return G1Projective::zero();
        }
        if self.is_one {
            return p.into_group();
        }

        // Affine points for all 8 nonzero `(d1, d2)` JSF combinations:
        //   phi(P)      = (beta * x, y)
        //   P + phi(P)  = (beta^2 * x, -y)  (free!)
        //   P - phi(P)  = precomputed affine
        let bx = fq_mul(BETA, p.x);
        let b2x = fq_mul(BETA_SQ, p.x);
        let phi_p = G1Affine::new_unchecked(bx, p.y);
        let p_plus_phi = G1Affine::new_unchecked(b2x, fq_neg(p.y));

        // Index = (d1 + 1) * 3 + (d2 + 1):
        //   0: (-1, -1) = -(P + phi(P))
        //   1: (-1,  0) = -P
        //   2: (-1, +1) = -(P - phi(P))
        //   3: ( 0, -1) = -phi(P)
        //   4: ( 0,  0) = identity (unused)
        //   5: ( 0, +1) = +phi(P)
        //   6: (+1, -1) = +(P - phi(P))
        //   7: (+1,  0) = +P
        //   8: (+1, +1) = +(P + phi(P))
        let table = [
            -p_plus_phi,
            -p,
            -p_minus_phi,
            -phi_p,
            G1Affine::zero(),
            phi_p,
            p_minus_phi,
            p,
            p_plus_phi,
        ];

        let mut acc = table[self.digits[self.len - 1] as usize].into_group();
        for &code in self.digits[..self.len - 1].iter().rev() {
            g1_double_in_place(&mut acc);
            if code != 4 {
                g1_add_mixed_in_place(&mut acc, &table[code as usize]);
            }
        }
        acc
    }

    /// Single-point G1 scalar multiplication using 2D GLV JSF.
    #[cfg(test)]
    pub(crate) fn mul_single(&self, p: G1Affine) -> G1Projective {
        use ark_ff::Field;
        if p.infinity || (!self.is_one && self.len == 0) {
            return G1Projective::zero();
        }
        if self.is_one {
            return p.into_group();
        }
        let p_minus_phi = if p.x.is_zero() {
            G1Affine::zero()
        } else {
            let inv_x = p.x.inverse().unwrap();
            let mut neg_two_y = p.y.double();
            neg_two_y.neg_in_place();
            let slope = neg_two_y * BETA_MINUS_ONE_INV * inv_x;
            let x3 = slope.square() + BETA_SQ * p.x;
            let y3 = slope * (p.x - x3) - p.y;
            G1Affine::new_unchecked(x3, y3)
        };
        self.mul_with_p_minus_phi(p, p_minus_phi)
    }
}

/// Computes `P - phi(P)` in affine for a chunk of `G1` points using one `Fq` batch inversion.
fn batch_p_minus_phi(
    points: &[G1Affine],
    out: &mut [G1Affine],
    denoms: &mut [Fq],
    prefix: &mut [Fq],
) {
    let m = points.len();
    for i in 0..m {
        let p = points[i];
        denoms[i] = if p.infinity || p.x.is_zero() {
            Fq::one()
        } else {
            p.x
        };
    }
    batch_invert_fq(&mut denoms[..m], &mut prefix[..m]);
    for i in 0..m {
        let p = points[i];
        if p.infinity || p.x.is_zero() {
            out[i] = G1Affine::zero();
        } else {
            let neg_two_y = fq_neg(fq_double(p.y));
            let slope = fq_mul(fq_mul(neg_two_y, BETA_MINUS_ONE_INV), denoms[i]);
            let x3 = fq_add(fq_square(slope), fq_mul(BETA_SQ, p.x));
            let y3 = fq_sub(fq_mul(slope, fq_sub(p.x, x3)), p.y);
            out[i] = G1Affine::new_unchecked(x3, y3);
        }
    }
}

const G1_CHUNK: usize = 64;

#[inline(never)]
fn fold_g1_chunk(
    out_c: &mut [G1Affine],
    l_c: &[G1Affine],
    r_c: &[G1Affine],
    decomp: &G1GlvDecomp,
) {
    let m = out_c.len();
    let mut diff_aff = [G1Affine::zero(); G1_CHUNK];
    let mut denoms = [Fq::one(); G1_CHUNK];
    let mut prefix = [Fq::one(); G1_CHUNK];
    batch_p_minus_phi(r_c, &mut diff_aff[..m], &mut denoms[..m], &mut prefix[..m]);

    let mut proj = [G1Projective::zero(); G1_CHUNK];
    for i in 0..m {
        let mut acc = decomp.mul_with_p_minus_phi(r_c[i], diff_aff[i]);
        g1_add_mixed_in_place(&mut acc, &l_c[i]);
        proj[i] = acc;
    }
    g1_batch_normalize(&proj[..m], out_c, &mut prefix[..m]);
}

/// Computes `out[i] = left[i] + [scalar] * right[i]` in affine using a shared `G1GlvDecomp`.
pub(crate) fn fold_g1_with_decomp(
    left: &[G1Affine],
    right: &[G1Affine],
    decomp: &G1GlvDecomp,
) -> Vec<G1Affine> {
    let len = left.len();
    debug_assert_eq!(len, right.len());
    if len == 0 {
        return Vec::new();
    }
    let threads = rayon::current_num_threads().max(1);
    let chunk_size = if len <= 8 {
        len
    } else {
        len.div_ceil(threads * 4).clamp(8, G1_CHUNK)
    };

    let mut out = vec![G1Affine::zero(); len];
    out.par_chunks_mut(chunk_size)
        .zip(left.par_chunks(chunk_size))
        .zip(right.par_chunks(chunk_size))
        .for_each(|((out_c, l_c), r_c)| fold_g1_chunk(out_c, l_c, r_c, decomp));
    out
}

#[inline(never)]
fn scale_g1_pair_chunk(
    oa_c: &mut [G1Affine],
    ob_c: &mut [G1Affine],
    a_c: &[G1Affine],
    b_c: &[G1Affine],
    s_c: &[Fr],
) {
    let m = oa_c.len();
    // Batch-invert x coordinates for both a_c and b_c in one Fq inversion.
    let mut diff_a = [G1Affine::zero(); G1_CHUNK];
    let mut diff_b = [G1Affine::zero(); G1_CHUNK];
    let mut denoms = [Fq::one(); 2 * G1_CHUNK];
    let mut prefix = [Fq::one(); 2 * G1_CHUNK];
    for i in 0..m {
        denoms[i] = if a_c[i].infinity || a_c[i].x.is_zero() {
            Fq::one()
        } else {
            a_c[i].x
        };
        denoms[m + i] = if b_c[i].infinity || b_c[i].x.is_zero() {
            Fq::one()
        } else {
            b_c[i].x
        };
    }
    batch_invert_fq(&mut denoms[..2 * m], &mut prefix[..2 * m]);
    for i in 0..m {
        let pa = a_c[i];
        if !pa.infinity && !pa.x.is_zero() {
            let neg_two_y = fq_neg(fq_double(pa.y));
            let slope = fq_mul(fq_mul(neg_two_y, BETA_MINUS_ONE_INV), denoms[i]);
            let x3 = fq_add(fq_square(slope), fq_mul(BETA_SQ, pa.x));
            let y3 = fq_sub(fq_mul(slope, fq_sub(pa.x, x3)), pa.y);
            diff_a[i] = G1Affine::new_unchecked(x3, y3);
        }
        let pb = b_c[i];
        if !pb.infinity && !pb.x.is_zero() {
            let neg_two_y = fq_neg(fq_double(pb.y));
            let slope = fq_mul(fq_mul(neg_two_y, BETA_MINUS_ONE_INV), denoms[m + i]);
            let x3 = fq_add(fq_square(slope), fq_mul(BETA_SQ, pb.x));
            let y3 = fq_sub(fq_mul(slope, fq_sub(pb.x, x3)), pb.y);
            diff_b[i] = G1Affine::new_unchecked(x3, y3);
        }
    }

    let mut proj = [G1Projective::zero(); 2 * G1_CHUNK];
    for i in 0..m {
        let decomp = G1GlvDecomp::from_scalar(&s_c[i]);
        proj[i] = decomp.mul_with_p_minus_phi(a_c[i], diff_a[i]);
        proj[m + i] = decomp.mul_with_p_minus_phi(b_c[i], diff_b[i]);
    }
    let mut norm = [G1Affine::zero(); 2 * G1_CHUNK];
    g1_batch_normalize(&proj[..2 * m], &mut norm[..2 * m], &mut prefix[..2 * m]);
    oa_c.copy_from_slice(&norm[..m]);
    ob_c.copy_from_slice(&norm[m..2 * m]);
}

/// Scales two parallel `G1` slices `(a, b)` by the same `scalars` slice,
/// decomposing each `scalars[i]` once and sharing it across `(a[i], b[i])`.
pub(crate) fn scale_g1_pair(
    a: &[G1Affine],
    b: &[G1Affine],
    scalars: &[Fr],
) -> (Vec<G1Affine>, Vec<G1Affine>) {
    let len = a.len();
    debug_assert_eq!(len, b.len());
    debug_assert_eq!(len, scalars.len());
    if len == 0 {
        return (Vec::new(), Vec::new());
    }
    let threads = rayon::current_num_threads().max(1);
    let chunk_size = if len <= 8 {
        len
    } else {
        len.div_ceil(threads * 4).clamp(8, G1_CHUNK)
    };

    let mut out_a = vec![G1Affine::zero(); len];
    let mut out_b = vec![G1Affine::zero(); len];
    out_a
        .par_chunks_mut(chunk_size)
        .zip(out_b.par_chunks_mut(chunk_size))
        .zip(a.par_chunks(chunk_size))
        .zip(b.par_chunks(chunk_size))
        .zip(scalars.par_chunks(chunk_size))
        .for_each(|((((oa_c, ob_c), a_c), b_c), s_c)| {
            scale_g1_pair_chunk(oa_c, ob_c, a_c, b_c, s_c);
        });
    (out_a, out_b)
}

// ============================================================================
// G2 4D Frobenius GLV (4x4 unimodular lattice + batch-affine 16-entry subset table)
// ============================================================================

/// Frobenius endomorphism `psi(Q) = (x^p * TWIST_MUL_BY_Q_X, y^p * TWIST_MUL_BY_Q_Y) = [p]Q`
/// on prime-order `G2`.
#[inline(always)]
fn psi_g2(q: G2Affine) -> G2Affine {
    if q.infinity {
        return q;
    }
    let x = fq2_mul(Fq2::new(q.x.c0, fq_neg(q.x.c1)), Bn254Config::TWIST_MUL_BY_Q_X);
    let y = fq2_mul(Fq2::new(q.y.c0, fq_neg(q.y.c1)), Bn254Config::TWIST_MUL_BY_Q_Y);
    G2Affine::new_unchecked(x, y)
}

/// `psi^2(x, y) = (beta * x, -y)` on `G2` (2 `Fq` muls + 1 negation).
#[inline(always)]
fn psi2_g2(q: G2Affine) -> G2Affine {
    if q.infinity {
        return q;
    }
    let x = fq2_mul_by_fp(q.x, BETA);
    G2Affine::new_unchecked(x, fq2_neg(q.y))
}

/// Pre-decomposed BN254 scalar for 4D Frobenius GLV multiplication on `G2`.
/// Decomposes `s = k0 + k1*p + k2*p^2 + k3*p^3 (mod r)` with every `|k_j| < 2^64`.
#[derive(Clone, Copy)]
pub(crate) struct G2GlvDecomp {
    /// Whether each component `k_j` is negative.
    neg: [bool; 4],
    /// Pre-extracted 4-bit bit-slices from LSB to MSB (`0..16`).
    nibbles: [u8; 64],
    /// Number of active bit-slices (0 if scalar is 0; highest nonzero bit + 1 otherwise).
    len: usize,
    is_one: bool,
}

impl G2GlvDecomp {
    pub(crate) fn from_scalar(s: &Fr) -> Self {
        if s.is_zero() {
            return Self {
                neg: [false; 4],
                nibbles: [0; 64],
                len: 0,
                is_one: false,
            };
        }
        if s.is_one() {
            return Self {
                neg: [false; 4],
                nibbles: [0; 64],
                len: 0,
                is_one: true,
            };
        }

        let limbs = s.into_bigint().0;
        let k_lo = (limbs[0] as u128) | ((limbs[1] as u128) << 64);

        let mut qs = [0u128; 4];
        for i in 0..4 {
            qs[i] = mul_4x3_round_shift_256(limbs, G2_G[i]);
        }

        // Lattice coupling `2*(v_0 - v_3) - v_2 = -1` (where `v_i = row0(B^-1)_i * r`)
        // prevents all four Babai rounding errors from hitting their upper bounds at once,
        // keeping `|k_0| <= 1.842237e19 < u64::MAX` (~0.13% headroom, worst at `s/r ≈ 0.529`).
        // All `|k_j| < 2^64`, so computing mod 2^128 and casting to i128 is exact.
        let mut neg = [false; 4];
        let mut mags = [0u64; 4];
        for j in 0..4 {
            let mut acc = if j == 0 { k_lo } else { 0u128 };
            for i in 0..4 {
                acc = acc.wrapping_sub(qs[i].wrapping_mul(G2_BASIS[i][j] as u128));
            }
            let kj = acc as i128;
            neg[j] = kj < 0;
            let mag = kj.unsigned_abs();
            debug_assert!(mag <= u64::MAX as u128);
            mags[j] = mag as u64;
        }

        let union = mags[0] | mags[1] | mags[2] | mags[3];
        let len = if union == 0 {
            0
        } else {
            64 - union.leading_zeros() as usize
        };

        let mut nibbles = [0u8; 64];
        for b in 0..len {
            let bit0 = ((mags[0] >> b) & 1) as u8;
            let bit1 = ((mags[1] >> b) & 1) as u8;
            let bit2 = ((mags[2] >> b) & 1) as u8;
            let bit3 = ((mags[3] >> b) & 1) as u8;
            nibbles[b] = bit0 | (bit1 << 1) | (bit2 << 2) | (bit3 << 3);
        }

        Self {
            neg,
            nibbles,
            len,
            is_one: false,
        }
    }

    /// Evaluates `[s]Q` given the precomputed 16-entry affine subset-sum table for `(Q, self.neg)`.
    #[inline]
    fn eval_with_table(&self, table: &[G2Affine; 16]) -> G2Projective {
        if self.is_one {
            return table[1].into_group();
        }
        if self.len == 0 {
            return G2Projective::zero();
        }
        let mut acc = table[self.nibbles[self.len - 1] as usize].into_group();
        for &mask in self.nibbles[..self.len - 1].iter().rev() {
            g2_double_in_place(&mut acc);
            if mask != 0 {
                g2_add_mixed_in_place(&mut acc, &table[mask as usize]);
            }
        }
        acc
    }

    /// Single-point G2 scalar multiplication using 4D Frobenius GLV.
    #[cfg(test)]
    pub(crate) fn mul_single(&self, q: G2Affine) -> G2Projective {
        if q.infinity || (!self.is_one && self.len == 0) {
            return G2Projective::zero();
        }
        if self.is_one {
            return q.into_group();
        }
        let mut table = [G2Affine::zero(); 16];
        let mut proj = [G2Projective::zero(); 11];
        fill_g2_subset_proj(q, self.neg, &mut table, &mut proj);
        let mut norm = [G2Affine::zero(); 11];
        let mut prefix = [Fq2::zero(); 11];
        g2_batch_normalize(&proj, &mut norm, &mut prefix);
        write_g2_subset_affine(&mut table, &norm);
        self.eval_with_table(&table)
    }
}

/// Fills singleton entries `{1, 2, 4, 8}` of `table` in affine and writes the 11 non-singleton
/// subset sums into `proj[0..11]` in order:
/// `[3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]`.
#[inline]
fn fill_g2_subset_proj(
    q: G2Affine,
    neg: [bool; 4],
    table: &mut [G2Affine; 16],
    proj: &mut [G2Projective; 11],
) {
    if q.infinity {
        *table = [G2Affine::zero(); 16];
        *proj = [G2Projective::zero(); 11];
        return;
    }
    let q1 = psi_g2(q);
    let q2 = psi2_g2(q);
    let q3 = psi2_g2(q1);

    let p0 = if neg[0] { -q } else { q };
    let p1 = if neg[1] { -q1 } else { q1 };
    let p2 = if neg[2] { -q2 } else { q2 };
    let p3 = if neg[3] { -q3 } else { q3 };

    table[0] = G2Affine::zero();
    table[1] = p0;
    table[2] = p1;
    table[4] = p2;
    table[8] = p3;

    let add_aff = |a: G2Affine, b: G2Affine| -> G2Projective {
        let mut p = a.into_group();
        g2_add_mixed_in_place(&mut p, &b);
        p
    };
    let add_mixed = |mut p: G2Projective, b: G2Affine| -> G2Projective {
        g2_add_mixed_in_place(&mut p, &b);
        p
    };

    // Pair sums
    let s3 = add_aff(p0, p1); // mask 3 = p0 + p1
    let s5 = if neg[0] != neg[2] {
        let x = fq2_mul_by_fp(q.x, BETA_SQ);
        G2Affine::new_unchecked(x, fq2_neg(p0.y)).into_group()
    } else {
        add_aff(p0, p2)
    };
    let s6 = add_aff(p1, p2); // mask 6 = p1 + p2
    let s7 = add_mixed(s3, p2); // mask 7 = p0 + p1 + p2

    let s9 = add_aff(p0, p3); // mask 9 = p0 + p3
    let s10 = if neg[1] != neg[3] {
        let x = fq2_mul_by_fp(q1.x, BETA_SQ);
        G2Affine::new_unchecked(x, fq2_neg(p1.y)).into_group()
    } else {
        add_aff(p1, p3)
    };
    let s11 = add_mixed(s3, p3); // mask 11 = p0 + p1 + p3
    let s12 = add_aff(p2, p3); // mask 12 = p2 + p3
    let s13 = add_mixed(s5, p3); // mask 13 = p0 + p2 + p3
    let s14 = add_mixed(s6, p3); // mask 14 = p1 + p2 + p3
    let s15 = add_mixed(s7, p3); // mask 15 = p0 + p1 + p2 + p3

    proj[0] = s3;
    proj[1] = s5;
    proj[2] = s6;
    proj[3] = s7;
    proj[4] = s9;
    proj[5] = s10;
    proj[6] = s11;
    proj[7] = s12;
    proj[8] = s13;
    proj[9] = s14;
    proj[10] = s15;
}

#[inline]
fn write_g2_subset_affine(table: &mut [G2Affine; 16], norm: &[G2Affine]) {
    table[3] = norm[0];
    table[5] = norm[1];
    table[6] = norm[2];
    table[7] = norm[3];
    table[9] = norm[4];
    table[10] = norm[5];
    table[11] = norm[6];
    table[12] = norm[7];
    table[13] = norm[8];
    table[14] = norm[9];
    table[15] = norm[10];
}

const G2_CHUNK: usize = 16;

#[inline(never)]
fn fold_g2_chunk(
    out_c: &mut [G2Affine],
    l_c: &[G2Affine],
    r_c: &[G2Affine],
    decomp: &G2GlvDecomp,
) {
    let m = out_c.len();
    if decomp.is_one {
        let mut proj = [G2Projective::zero(); G2_CHUNK];
        let mut prefix = [Fq2::zero(); G2_CHUNK];
        for i in 0..m {
            let mut acc = r_c[i].into_group();
            g2_add_mixed_in_place(&mut acc, &l_c[i]);
            proj[i] = acc;
        }
        g2_batch_normalize(&proj[..m], out_c, &mut prefix[..m]);
        return;
    }
    if decomp.len == 0 {
        out_c.copy_from_slice(l_c);
        return;
    }

    let mut tables = [[G2Affine::zero(); 16]; G2_CHUNK];
    let mut sub_proj = [G2Projective::zero(); G2_CHUNK * 11];
    for i in 0..m {
        let slice: &mut [G2Projective; 11] =
            (&mut sub_proj[i * 11..(i + 1) * 11]).try_into().unwrap();
        fill_g2_subset_proj(r_c[i], decomp.neg, &mut tables[i], slice);
    }
    let mut sub_norm = [G2Affine::zero(); G2_CHUNK * 11];
    let mut prefix = [Fq2::zero(); G2_CHUNK * 11];
    g2_batch_normalize(&sub_proj[..m * 11], &mut sub_norm[..m * 11], &mut prefix[..m * 11]);
    let mut acc_proj = [G2Projective::zero(); G2_CHUNK];
    for i in 0..m {
        if r_c[i].infinity {
            acc_proj[i] = l_c[i].into_group();
        } else {
            write_g2_subset_affine(&mut tables[i], &sub_norm[i * 11..(i + 1) * 11]);
            let mut acc = decomp.eval_with_table(&tables[i]);
            g2_add_mixed_in_place(&mut acc, &l_c[i]);
            acc_proj[i] = acc;
        }
    }
    g2_batch_normalize(&acc_proj[..m], out_c, &mut prefix[..m]);
}

#[inline(never)]
fn scale_g2_chunk(out_c: &mut [G2Affine], p_c: &[G2Affine], s_c: &[Fr]) {
    let m = out_c.len();
    let mut decomps = [G2GlvDecomp {
        neg: [false; 4],
        nibbles: [0; 64],
        len: 0,
        is_one: false,
    }; G2_CHUNK];
    let mut tables = [[G2Affine::zero(); 16]; G2_CHUNK];
    let mut sub_proj = [G2Projective::zero(); G2_CHUNK * 11];
    for i in 0..m {
        decomps[i] = G2GlvDecomp::from_scalar(&s_c[i]);
        if !p_c[i].infinity && !decomps[i].is_one && decomps[i].len > 0 {
            let slice: &mut [G2Projective; 11] =
                (&mut sub_proj[i * 11..(i + 1) * 11]).try_into().unwrap();
            fill_g2_subset_proj(p_c[i], decomps[i].neg, &mut tables[i], slice);
        }
    }
    let mut sub_norm = [G2Affine::zero(); G2_CHUNK * 11];
    let mut prefix = [Fq2::zero(); G2_CHUNK * 11];
    g2_batch_normalize(&sub_proj[..m * 11], &mut sub_norm[..m * 11], &mut prefix[..m * 11]);
    let mut acc_proj = [G2Projective::zero(); G2_CHUNK];
    for i in 0..m {
        if p_c[i].infinity || (!decomps[i].is_one && decomps[i].len == 0) {
            acc_proj[i] = G2Projective::zero();
        } else if decomps[i].is_one {
            acc_proj[i] = p_c[i].into_group();
        } else {
            write_g2_subset_affine(&mut tables[i], &sub_norm[i * 11..(i + 1) * 11]);
            acc_proj[i] = decomps[i].eval_with_table(&tables[i]);
        }
    }
    g2_batch_normalize(&acc_proj[..m], out_c, &mut prefix[..m]);
}

/// Computes `out[i] = left[i] + [scalar] * right[i]` in affine using a shared `G2GlvDecomp`.
pub(crate) fn fold_g2_with_decomp(
    left: &[G2Affine],
    right: &[G2Affine],
    decomp: &G2GlvDecomp,
) -> Vec<G2Affine> {
    let len = left.len();
    debug_assert_eq!(len, right.len());
    if len == 0 {
        return Vec::new();
    }
    let threads = rayon::current_num_threads().max(1);
    let chunk_size = if len <= 2 {
        len
    } else {
        len.div_ceil(threads * 4).clamp(2, G2_CHUNK)
    };

    let mut out = vec![G2Affine::zero(); len];
    out.par_chunks_mut(chunk_size)
        .zip(left.par_chunks(chunk_size))
        .zip(right.par_chunks(chunk_size))
        .for_each(|((out_c, l_c), r_c)| fold_g2_chunk(out_c, l_c, r_c, decomp));
    out
}

/// Scales `points[i]` by `scalars[i]` in affine using 4D Frobenius GLV with chunked batch inversion.
/// Precondition: every non-infinity point in `points` must lie in the prime-order `G2` subgroup.
pub(crate) fn scale_g2(points: &[G2Affine], scalars: &[Fr]) -> Vec<G2Affine> {
    let len = points.len();
    debug_assert_eq!(len, scalars.len());
    if len == 0 {
        return Vec::new();
    }
    let threads = rayon::current_num_threads().max(1);
    let chunk_size = if len <= 2 {
        len
    } else {
        len.div_ceil(threads * 4).clamp(2, G2_CHUNK)
    };

    let mut out = vec![G2Affine::zero(); len];
    out.par_chunks_mut(chunk_size)
        .zip(points.par_chunks(chunk_size))
        .zip(scalars.par_chunks(chunk_size))
        .for_each(|((out_c, p_c), s_c)| scale_g2_chunk(out_c, p_c, s_c));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::CurveGroup;
    use ark_ff::Field;
    use ark_std::UniformRand;
    use rand_core::SeedableRng;

    fn edge_scalars(rng: &mut rand_chacha::ChaChaRng, random_count: usize) -> Vec<Fr> {
        let mut out = vec![
            Fr::zero(),
            Fr::one(),
            -Fr::one(),
            Fr::from(2u64),
            -Fr::from(2u64),
            Fr::from(3u64),
            Fr::from(u64::MAX),
            Fr::from(1u128 << 64),
            Fr::from(G1_C0),
            Fr::from(G1_C1),
            Fr::from(G1_C2),
            Fr::from(U),
            Fr::from(6 * U + 2),
        ];
        // Include r/2, r/2 +- 1, and extremal G2 GLV scalar (s/r ≈ 0.529, |k_0| ≈ 1.842233e19).
        let half = Fr::from(2u64).inverse().unwrap();
        out.push(half);
        out.push(half + Fr::one());
        out.push(half - Fr::one());
        out.push(
            Fr::from_bigint(ark_ff::BigInt([
                0xb9bd_7bf6_fd43_0c74,
                0x8e15_1684_a671_c845,
                0x7cea_ee7b_9921_4fea,
                0x1999_88cd_ee80_cee2,
            ]))
            .unwrap(),
        );
        for _ in 0..random_count {
            out.push(Fr::rand(rng));
        }
        out
    }

    #[test]
    fn g1_glv_matches_ark_on_edge_and_random_scalars() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0x61_6176);
        let scalars = edge_scalars(&mut rng, 512);
        let points = [
            G1Affine::zero(),
            G1Affine::generator(),
            -G1Affine::generator(),
            G1Projective::rand(&mut rng).into_affine(),
            G1Projective::rand(&mut rng).into_affine(),
        ];
        for s in &scalars {
            let decomp = G1GlvDecomp::from_scalar(s);
            for &p in &points {
                let expected = p.mul_bigint(s.into_bigint());
                let actual = decomp.mul_single(p);
                assert_eq!(actual, expected, "G1 GLV mismatch for s={s}");
            }
        }

        // Test batched fold and pair scale across chunk boundaries.
        for len in [0, 1, 7, 16, 63, 64, 65, 130] {
            let left: Vec<G1Affine> = (0..len)
                .map(|i| {
                    if i % 9 == 0 {
                        G1Affine::zero()
                    } else {
                        G1Projective::rand(&mut rng).into_affine()
                    }
                })
                .collect();
            let right: Vec<G1Affine> = (0..len)
                .map(|i| {
                    if i % 7 == 2 {
                        G1Affine::zero()
                    } else {
                        G1Projective::rand(&mut rng).into_affine()
                    }
                })
                .collect();
            let s = Fr::rand(&mut rng);
            let decomp = G1GlvDecomp::from_scalar(&s);
            let folded = fold_g1_with_decomp(&left, &right, &decomp);
            let expected: Vec<G1Affine> = left
                .iter()
                .zip(right.iter())
                .map(|(l, r)| (r.mul_bigint(s.into_bigint()) + l).into_affine())
                .collect();
            assert_eq!(folded, expected, "G1 fold len={len}");

            let sc: Vec<Fr> = (0..len).map(|i| scalars[i % scalars.len()]).collect();
            let (sa, sb) = scale_g1_pair(&left, &right, &sc);
            let exp_a: Vec<G1Affine> = left
                .iter()
                .zip(sc.iter())
                .map(|(p, si)| p.mul_bigint(si.into_bigint()).into_affine())
                .collect();
            let exp_b: Vec<G1Affine> = right
                .iter()
                .zip(sc.iter())
                .map(|(p, si)| p.mul_bigint(si.into_bigint()).into_affine())
                .collect();
            assert_eq!(sa, exp_a, "G1 scale_a len={len}");
            assert_eq!(sb, exp_b, "G1 scale_b len={len}");
        }
    }

    #[test]
    fn g2_glv_matches_ark_on_edge_and_random_scalars() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0x62_6176);
        let scalars = edge_scalars(&mut rng, 512);
        let points = [
            G2Affine::zero(),
            G2Affine::generator(),
            -G2Affine::generator(),
            G2Projective::rand(&mut rng).into_affine(),
            G2Projective::rand(&mut rng).into_affine(),
        ];
        for s in &scalars {
            let decomp = G2GlvDecomp::from_scalar(s);
            for &q in &points {
                let expected = q.mul_bigint(s.into_bigint());
                let actual = decomp.mul_single(q);
                assert_eq!(actual, expected, "G2 GLV mismatch for s={s}");
            }
        }

        // Test batched fold and scale across chunk boundaries.
        for len in [0, 1, 3, 4, 15, 16, 17, 40] {
            let left: Vec<G2Affine> = (0..len)
                .map(|i| {
                    if i % 9 == 0 {
                        G2Affine::zero()
                    } else {
                        G2Projective::rand(&mut rng).into_affine()
                    }
                })
                .collect();
            let right: Vec<G2Affine> = (0..len)
                .map(|i| {
                    if i % 7 == 2 {
                        G2Affine::zero()
                    } else {
                        G2Projective::rand(&mut rng).into_affine()
                    }
                })
                .collect();
            let s = Fr::rand(&mut rng);
            let decomp = G2GlvDecomp::from_scalar(&s);
            let folded = fold_g2_with_decomp(&left, &right, &decomp);
            let expected: Vec<G2Affine> = left
                .iter()
                .zip(right.iter())
                .map(|(l, r)| (r.mul_bigint(s.into_bigint()) + l).into_affine())
                .collect();
            assert_eq!(folded, expected, "G2 fold len={len}");

            let sc: Vec<Fr> = (0..len).map(|i| scalars[i % scalars.len()]).collect();
            let scaled = scale_g2(&right, &sc);
            let exp_s: Vec<G2Affine> = right
                .iter()
                .zip(sc.iter())
                .map(|(q, si)| q.mul_bigint(si.into_bigint()).into_affine())
                .collect();
            assert_eq!(scaled, exp_s, "G2 scale len={len}");
        }
    }
}
