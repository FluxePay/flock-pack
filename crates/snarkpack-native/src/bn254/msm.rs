use crate::bn254::{
    cast_slice, g1_add_in_place, g1_add_mixed_in_place, g2_add_in_place, g2_add_mixed_in_place,
};
use ark_bn254::{G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{AffineRepr, Group, VariableBaseMSM};
use ark_ff::{PrimeField, Zero};
use rayon::prelude::*;
use std::any::Any;

/// Number of scalars per parallel digit-extraction chunk.
const DIGIT_CHUNK: usize = 512;

/// Choose Pippenger window width `c` so the `1 << (c - 1)` signed buckets stay inside L2 cache
/// while minimizing total window additions.
#[inline]
fn choose_window<G: AffineRepr>(n: usize) -> usize {
    if n < 32 {
        return 3;
    }
    let max_c = if std::mem::size_of::<G::Group>() > 128 {
        12
    } else {
        13
    };
    (n.ilog2() as usize).saturating_sub(3).clamp(4, max_c)
}

/// Extract `c` bits (`1 <= c <= 14`) starting at `bit_offset` from little-endian `limbs`.
#[inline(always)]
fn extract_bits(limbs: &[u64], bit_offset: usize, c: usize) -> u64 {
    let limb_idx = bit_offset / 64;
    if limb_idx >= limbs.len() {
        return 0;
    }
    let shift = bit_offset % 64;
    let mask = (1u64 << c) - 1;
    let lo = limbs[limb_idx] >> shift;
    if shift + c <= 64 || limb_idx + 1 >= limbs.len() {
        lo & mask
    } else {
        let hi = limbs[limb_idx + 1] << (64 - shift);
        (lo | hi) & mask
    }
}

/// Signed radix-`2^c` digits for a scalar slice, stored in parallel chunks with
/// window-major layout inside each chunk: `chunks[ch][w * chunk_len + i]`.
/// Every digit `d` satisfies `-(1 << (c - 1)) <= d <= (1 << (c - 1))`.
struct PreparedDigits {
    c: usize,
    num_windows: usize,
    len: usize,
    chunks: Vec<Vec<i16>>,
}

impl PreparedDigits {
    fn new<F: PrimeField>(scalars: &[F], c: usize) -> Self {
        let len = scalars.len();
        let num_bits = F::MODULUS_BIT_SIZE as usize;
        // Because every canonical scalar satisfies s < 2^num_bits, the top window
        // has at most (c - 1) scalar bits plus carry <= 1, so raw <= 1 << (c - 1).
        let num_windows = (num_bits + 1).div_ceil(c);
        if len == 0 {
            return Self {
                c,
                num_windows,
                len: 0,
                chunks: Vec::new(),
            };
        }
        let radix = 1u64 << c;
        let half = 1u64 << (c - 1);

        let chunks = scalars
            .par_chunks(DIGIT_CHUNK)
            .map(|sc| {
                let m = sc.len();
                let mut buf = vec![0i16; num_windows * m];
                for (i, s) in sc.iter().enumerate() {
                    if s.is_zero() {
                        continue;
                    }
                    let bigint = s.into_bigint();
                    let limbs = bigint.as_ref();
                    let mut carry = 0u64;
                    for w in 0..num_windows {
                        let raw = extract_bits(limbs, w * c, c) + carry;
                        let digit: i16 = if w + 1 == num_windows {
                            debug_assert!(raw <= half);
                            carry = 0;
                            raw as i16
                        } else if raw >= radix {
                            carry = 1;
                            0
                        } else if raw >= half {
                            carry = 1;
                            (raw as i32 - radix as i32) as i16
                        } else {
                            carry = 0;
                            raw as i16
                        };
                        buf[w * m + i] = digit;
                    }
                    debug_assert_eq!(carry, 0);
                }
                buf
            })
            .collect();

        Self {
            c,
            num_windows,
            len,
            chunks,
        }
    }
}

/// Accumulate and reduce buckets for one window `w` over chunk range `chunk_start..chunk_end`.
fn eval_window_range<G>(
    bases: &[G],
    digits: &PreparedDigits,
    w: usize,
    chunk_start: usize,
    chunk_end: usize,
) -> G::Group
where
    G: AffineRepr,
    G::Group: VariableBaseMSM<MulBase = G>,
{
    let num_buckets = 1usize << (digits.c - 1);

    if let Some(g1_bases) = cast_slice::<G, G1Affine>(bases) {
        let mut buckets = vec![G1Projective::zero(); num_buckets];
        for ch in chunk_start..chunk_end {
            let base_start = ch * DIGIT_CHUNK;
            let m = (digits.len - base_start).min(DIGIT_CHUNK);
            let base_slice = &g1_bases[base_start..base_start + m];
            let digit_slice = &digits.chunks[ch][w * m..(w + 1) * m];
            for (base, &d) in base_slice.iter().zip(digit_slice.iter()) {
                if d > 0 {
                    g1_add_mixed_in_place(&mut buckets[(d - 1) as usize], base);
                } else if d < 0 {
                    let neg = -*base;
                    g1_add_mixed_in_place(&mut buckets[(-d - 1) as usize], &neg);
                }
            }
        }
        let mut running_sum = G1Projective::zero();
        let mut res = G1Projective::zero();
        for b in buckets.iter().rev() {
            g1_add_in_place(&mut running_sum, b);
            g1_add_in_place(&mut res, &running_sum);
        }
        return *(&res as &dyn Any).downcast_ref::<G::Group>().unwrap();
    }

    if let Some(g2_bases) = cast_slice::<G, G2Affine>(bases) {
        let mut buckets = vec![G2Projective::zero(); num_buckets];
        for ch in chunk_start..chunk_end {
            let base_start = ch * DIGIT_CHUNK;
            let m = (digits.len - base_start).min(DIGIT_CHUNK);
            let base_slice = &g2_bases[base_start..base_start + m];
            let digit_slice = &digits.chunks[ch][w * m..(w + 1) * m];
            for (base, &d) in base_slice.iter().zip(digit_slice.iter()) {
                if d > 0 {
                    g2_add_mixed_in_place(&mut buckets[(d - 1) as usize], base);
                } else if d < 0 {
                    let neg = -*base;
                    g2_add_mixed_in_place(&mut buckets[(-d - 1) as usize], &neg);
                }
            }
        }
        let mut running_sum = G2Projective::zero();
        let mut res = G2Projective::zero();
        for b in buckets.iter().rev() {
            g2_add_in_place(&mut running_sum, b);
            g2_add_in_place(&mut res, &running_sum);
        }
        return *(&res as &dyn Any).downcast_ref::<G::Group>().unwrap();
    }

    let mut buckets = vec![G::Group::zero(); num_buckets];

    for ch in chunk_start..chunk_end {
        let base_start = ch * DIGIT_CHUNK;
        let m = (digits.len - base_start).min(DIGIT_CHUNK);
        let base_slice = &bases[base_start..base_start + m];
        let digit_slice = &digits.chunks[ch][w * m..(w + 1) * m];
        for (base, &d) in base_slice.iter().zip(digit_slice.iter()) {
            if d > 0 {
                buckets[(d - 1) as usize] += base;
            } else if d < 0 {
                buckets[(-d - 1) as usize] -= base;
            }
        }
    }

    let mut running_sum = G::Group::zero();
    let mut res = G::Group::zero();
    for b in buckets.iter().rev() {
        running_sum += b;
        res += &running_sum;
    }
    res
}

/// Combine window sums `window_sums[0..num_windows]` via Horner's method with `c` doublings/step.
fn combine_windows<G: Group>(window_sums: &[G], c: usize) -> G {
    if window_sums.is_empty() {
        return G::zero();
    }
    let mut total = window_sums[window_sums.len() - 1];
    for sum_w in window_sums[..window_sums.len() - 1].iter().rev() {
        for _ in 0..c {
            total.double_in_place();
        }
        total += sum_w;
    }
    total
}

/// Signed w-NAF Pippenger MSM for a single `(bases, scalars)` pair.
pub(crate) fn msm<G>(bases: &[G], scalars: &[G::ScalarField]) -> G::Group
where
    G: AffineRepr,
    G::Group: VariableBaseMSM<MulBase = G>,
{
    let n = bases.len().min(scalars.len());
    if n == 0 {
        return G::Group::zero();
    }
    let bases = &bases[..n];
    let scalars = &scalars[..n];

    let c = choose_window::<G>(n);
    let digits = PreparedDigits::new(scalars, c);
    let num_windows = digits.num_windows;
    let num_chunks = digits.chunks.len();

    let threads = rayon::current_num_threads().max(1);
    let parts = if n < 2048 || num_windows >= threads * 3 || num_chunks <= 1 {
        1
    } else {
        (threads * 3).div_ceil(num_windows).min(4).min(num_chunks)
    };
    let chunks_per_part = num_chunks.div_ceil(parts);

    let partials: Vec<G::Group> = (0..num_windows * parts)
        .into_par_iter()
        .map(|task| {
            let w = task / parts;
            let p = task % parts;
            let ch_start = (p * chunks_per_part).min(num_chunks);
            let ch_end = ((p + 1) * chunks_per_part).min(num_chunks);
            if ch_start >= ch_end {
                G::Group::zero()
            } else {
                eval_window_range(bases, &digits, w, ch_start, ch_end)
            }
        })
        .collect();

    let mut window_sums = Vec::with_capacity(num_windows);
    for w in 0..num_windows {
        let mut sum = G::Group::zero();
        for p in 0..parts {
            sum += partials[w * parts + p];
        }
        window_sums.push(sum);
    }
    combine_windows(&window_sums, c)
}

/// Signed w-NAF Pippenger MSM for two base vectors sharing one scalar vector (e.g. KZG alpha/beta).
/// Computes signed digits once in parallel and schedules all windows across both bases together.
pub(crate) fn msm_pair<G>(
    bases_a: &[G],
    bases_b: &[G],
    scalars: &[G::ScalarField],
) -> (G::Group, G::Group)
where
    G: AffineRepr,
    G::Group: VariableBaseMSM<MulBase = G>,
{
    let n = bases_a.len().min(bases_b.len()).min(scalars.len());
    if n == 0 {
        return (G::Group::zero(), G::Group::zero());
    }
    let bases_a = &bases_a[..n];
    let bases_b = &bases_b[..n];
    let scalars = &scalars[..n];

    let c = choose_window::<G>(n);
    let digits = PreparedDigits::new(scalars, c);
    let num_windows = digits.num_windows;
    let num_chunks = digits.chunks.len();

    let threads = rayon::current_num_threads().max(1);
    let total_windows = 2 * num_windows;
    let parts = if n < 2048 || total_windows >= threads * 3 || num_chunks <= 1 {
        1
    } else {
        (threads * 3).div_ceil(total_windows).min(4).min(num_chunks)
    };
    let chunks_per_part = num_chunks.div_ceil(parts);

    let partials: Vec<G::Group> = (0..total_windows * parts)
        .into_par_iter()
        .map(|task| {
            let wp = task / parts;
            let p = task % parts;
            let is_b = wp >= num_windows;
            let w = if is_b { wp - num_windows } else { wp };
            let ch_start = (p * chunks_per_part).min(num_chunks);
            let ch_end = ((p + 1) * chunks_per_part).min(num_chunks);
            if ch_start >= ch_end {
                G::Group::zero()
            } else {
                let bases = if is_b { bases_b } else { bases_a };
                eval_window_range(bases, &digits, w, ch_start, ch_end)
            }
        })
        .collect();

    let mut sums_a = Vec::with_capacity(num_windows);
    let mut sums_b = Vec::with_capacity(num_windows);
    for w in 0..num_windows {
        let mut sa = G::Group::zero();
        let mut sb = G::Group::zero();
        for p in 0..parts {
            sa += partials[w * parts + p];
            sb += partials[(num_windows + w) * parts + p];
        }
        sums_a.push(sa);
        sums_b.push(sb);
    }
    (combine_windows(&sums_a, c), combine_windows(&sums_b, c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::{Fr, G1Affine, G1Projective, G2Affine, G2Projective};
    use ark_ec::CurveGroup;
    use ark_ff::One;
    use ark_std::UniformRand;
    use rand_core::SeedableRng;

    fn test_scalars(rng: &mut rand_chacha::ChaChaRng, n: usize) -> Vec<Fr> {
        let edge = [
            Fr::zero(),
            Fr::one(),
            -Fr::one(),
            Fr::from(2u64),
            -Fr::from(2u64),
            Fr::from((1u64 << 12) - 1),
            Fr::from(1u64 << 12),
            Fr::from((1u64 << 13) - 1),
            Fr::from(1u64 << 13),
            Fr::from(u64::MAX),
        ];
        (0..n)
            .map(|i| {
                if i < edge.len() {
                    edge[i]
                } else if i % 17 == 0 {
                    Fr::zero()
                } else {
                    Fr::rand(rng)
                }
            })
            .collect()
    }

    #[test]
    fn signed_wnaf_msm_matches_ark_g1_and_g2() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0x6d_736d);

        for n in [0, 1, 2, 3, 15, 31, 32, 33, 64, 257, 2047, 2048, 2049, 4100] {
            let scalars = test_scalars(&mut rng, n);
            let bigints: Vec<_> = scalars.iter().map(|s| s.into_bigint()).collect();

            let g1_a: Vec<G1Affine> = (0..n)
                .map(|i| {
                    if i % 19 == 0 {
                        G1Affine::zero()
                    } else {
                        G1Projective::rand(&mut rng).into_affine()
                    }
                })
                .collect();
            let g1_b: Vec<G1Affine> = (0..n)
                .map(|i| {
                    if i % 23 == 0 {
                        G1Affine::zero()
                    } else {
                        G1Projective::rand(&mut rng).into_affine()
                    }
                })
                .collect();

            let ref_a = G1Projective::msm_bigint(&g1_a, &bigints);
            let ref_b = G1Projective::msm_bigint(&g1_b, &bigints);
            assert_eq!(msm(&g1_a, &scalars), ref_a, "G1 msm mismatch n={n}");
            assert_eq!(
                msm_pair(&g1_a, &g1_b, &scalars),
                (ref_a, ref_b),
                "G1 msm_pair mismatch n={n}"
            );
        }

        for n in [0, 1, 2, 31, 32, 65, 257, 2050] {
            let scalars = test_scalars(&mut rng, n);
            let bigints: Vec<_> = scalars.iter().map(|s| s.into_bigint()).collect();

            let g2_a: Vec<G2Affine> = (0..n)
                .map(|i| {
                    if i % 13 == 0 {
                        G2Affine::zero()
                    } else {
                        G2Projective::rand(&mut rng).into_affine()
                    }
                })
                .collect();
            let g2_b: Vec<G2Affine> = (0..n)
                .map(|i| {
                    if i % 17 == 0 {
                        G2Affine::zero()
                    } else {
                        G2Projective::rand(&mut rng).into_affine()
                    }
                })
                .collect();

            let ref_a = G2Projective::msm_bigint(&g2_a, &bigints);
            let ref_b = G2Projective::msm_bigint(&g2_b, &bigints);
            assert_eq!(msm(&g2_a, &scalars), ref_a, "G2 msm mismatch n={n}");
            assert_eq!(
                msm_pair(&g2_a, &g2_b, &scalars),
                (ref_a, ref_b),
                "G2 msm_pair mismatch n={n}"
            );
        }
    }

    #[test]
    fn signed_wnaf_msm_matches_ark_bls12_381() {
        use ark_bls12_381::{Fr as BlsFr, G1Affine as BlsG1Affine, G1Projective as BlsG1};
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0x381_6d73);
        let n = 130;
        let scalars: Vec<BlsFr> = (0..n)
            .map(|i| match i {
                0 => BlsFr::zero(),
                1 => BlsFr::one(),
                2 => -BlsFr::one(),
                _ => BlsFr::rand(&mut rng),
            })
            .collect();
        let bigints: Vec<_> = scalars.iter().map(|s| s.into_bigint()).collect();
        let bases: Vec<BlsG1Affine> = (0..n)
            .map(|_| BlsG1::rand(&mut rng).into_affine())
            .collect();
        assert_eq!(msm(&bases, &scalars), BlsG1::msm_bigint(&bases, &bigints));
    }
}
