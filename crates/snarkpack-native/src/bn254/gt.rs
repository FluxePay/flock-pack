use crate::bn254::field::{cyclotomic_exp_six_u_plus_2, fq12_mul};
use ark_bn254::Fq12;
use ark_ff::{Field, Zero};

/// `6 * u + 2 = 29793968203157093288 = 0x1_9d79_7039_be76_3ba8` for BN254.
#[cfg(test)]
const SIX_U_PLUS_2: [u64; 2] = [0x9d79_7039_be76_3ba8, 0x1];

/// Exact BN254 prime-order `GT` membership check (`v != 0` and `v^r == 1`).
///
/// Checks `v != 0`, membership in `G_{Phi_12(q)}` via `frob4(v) * v == frob2(v)`,
/// and `v^(6u + 2) * frob1(v) * frob3(v) == frob2(v)` (equivalent to
/// `v^((6u + 2) + q - q^2 + q^3) == 1` inside `G_{Phi_12(q)}`, where
/// `gcd((6u + 2) + q - q^2 + q^3, q^4 - q^2 + 1) == r`).
#[inline]
pub(crate) fn is_in_gt_subgroup(v: &Fq12) -> bool {
    if v.is_zero() {
        return false;
    }
    let mut f2 = *v;
    f2.frobenius_map_in_place(2);
    let mut f4 = *v;
    f4.frobenius_map_in_place(4);
    if fq12_mul(&f4, v) != f2 {
        return false;
    }
    let mut f1 = *v;
    f1.frobenius_map_in_place(1);
    let mut f3 = *v;
    f3.frobenius_map_in_place(3);
    let exp = cyclotomic_exp_six_u_plus_2(v);
    fq12_mul(&fq12_mul(&exp, &f1), &f3) == f2
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::{Bn254, Fq, Fr, G1Projective, G2Projective};
    use ark_ec::pairing::Pairing;
    use ark_ff::{One, PrimeField};
    use ark_std::UniformRand;
    use rand_core::SeedableRng;

    fn naive_gt(v: &Fq12) -> bool {
        !v.is_zero() && v.pow(Fr::MODULUS) == Fq12::one()
    }

    #[test]
    fn fast_bn254_gt_check_matches_exact_r_torsion() {
        assert_eq!(
            (SIX_U_PLUS_2[0] as u128) | ((SIX_U_PLUS_2[1] as u128) << 64),
            6u128 * 4_965_661_367_192_848_881u128 + 2
        );
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0x67_7401);

        // Edge elements: zero, one, -one, small Fq elements.
        for v in [
            Fq12::zero(),
            Fq12::one(),
            -Fq12::one(),
            Fq12::from(2u64),
            Fq12::from(3u64),
        ] {
            assert_eq!(is_in_gt_subgroup(&v), naive_gt(&v));
        }
        assert!(!is_in_gt_subgroup(&Fq12::zero()));
        assert!(is_in_gt_subgroup(&Fq12::one()));
        assert!(!is_in_gt_subgroup(&-Fq12::one()));

        // Valid GT elements from pairings.
        let mut valid_gts = Vec::new();
        for _ in 0..16 {
            let gt = Bn254::pairing(G1Projective::rand(&mut rng), G2Projective::rand(&mut rng)).0;
            assert!(is_in_gt_subgroup(&gt));
            assert!(naive_gt(&gt));
            valid_gts.push(gt);
        }

        // Cofactor elements inside G_{Phi_12(q)} \ GT and mixed elements gt * cofactor.
        for i in 0..16 {
            let x = Fq12::rand(&mut rng);
            // Easy part of final exponentiation: x^((q^6 - 1)*(q^2 + 1)) lies in G_{Phi_12(q)}.
            let mut x_q6 = x;
            x_q6.frobenius_map_in_place(6);
            let y = x_q6 * x.inverse().unwrap();
            // y has order dividing q^6 + 1, generally NOT in G_{Phi_12(q)}.
            assert_eq!(is_in_gt_subgroup(&y), naive_gt(&y));

            let mut y_q2 = y;
            y_q2.frobenius_map_in_place(2);
            let cyc = y_q2 * y; // in G_{Phi_12(q)}
            let cof = cyc.pow(Fr::MODULUS); // nontrivial cofactor in G_{Phi_12(q)} \ GT
            assert!(!cof.is_one());
            assert!(!is_in_gt_subgroup(&cof));
            assert!(!naive_gt(&cof));

            let mixed = valid_gts[i] * cof;
            assert!(!is_in_gt_subgroup(&mixed));
            assert!(!naive_gt(&mixed));
        }

        // Random Fq12 elements and perturbed GT elements.
        for i in 0..32 {
            let r = Fq12::rand(&mut rng);
            assert_eq!(is_in_gt_subgroup(&r), naive_gt(&r));
            let mut bad = valid_gts[i % valid_gts.len()];
            bad.c1.c2.c1 += Fq::one();
            assert_eq!(is_in_gt_subgroup(&bad), naive_gt(&bad));
        }
    }
}
