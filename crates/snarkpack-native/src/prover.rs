use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup, VariableBaseMSM};
use ark_ff::{Field, One};
use ark_groth16::Proof;
use ark_poly::polynomial::{
    univariate::{DenseOrSparsePolynomial, DensePolynomial},
    DenseUVPolynomial,
};
use ark_std::Zero;

use rayon::prelude::*;
use std::ops::{AddAssign, MulAssign, Neg};

use super::{
    batch_into_affine, commitment,
    commitment::{VKey, WKey},
    compress,
    errors::Error,
    ip,
    proof::{AggregateProof, GipaProof, KZGOpening, TippMippProof},
    srs::ProverSRS,
    structured_scalar_power,
    transcript::Transcript,
};

/// Aggregate `n` zkSnark proofs, where `n` must be a power of two.
/// WARNING: transcript_include represents everything that should be included in
/// the transcript from outside the boundary of this function. This is especially
/// relevant for ALL public inputs of ALL individual proofs. In the regular case,
/// one should input ALL public inputs from ALL proofs aggregated. However, IF ALL the
/// public inputs are **fixed, and public before the aggregation time**, then there is
/// no need to hash those. The reason we specify this extra assumption is because hashing
/// the public inputs from the decoded form can take quite some time depending on the
/// number of proofs and public inputs (+100ms in our case). In the case of Filecoin, the only
/// non-fixed part of the public inputs are the challenges derived from a seed. Even though this
/// seed comes from a random beeacon, we are hashing this as a safety precaution.
pub fn aggregate_proofs<E: Pairing + std::fmt::Debug, T: Transcript<E>>(
    srs: &ProverSRS<E>,
    transcript: &mut T,
    proofs: &[Proof<E>],
) -> Result<AggregateProof<E>, Error> {
    if proofs.len() < 2 {
        return Err(Error::InvalidProof("invalid proof size < 2".to_string()));
    }
    if !proofs.len().is_power_of_two() {
        return Err(Error::InvalidProof(
            "invalid proof size: not power of two".to_string(),
        ));
    }

    if !srs.has_correct_len(proofs.len()) {
        return Err(Error::InvalidSRS("SRS len != proofs len".to_string()));
    }
    // We first commit to A B and C - these commitments are what the verifier
    // will use later to verify the TIPP and MIPP proofs
    par! {
        let a = proofs.iter().map(|proof| proof.a).collect::<Vec<_>>(),
        let b = proofs.iter().map(|proof| proof.b).collect::<Vec<_>>(),
        let c = proofs.iter().map(|proof| proof.c).collect::<Vec<_>>()
    };

    let n = proofs.len();
    let half = n / 2;
    let (a_l, a_r) = a.split_at(half);
    let (b_l, b_r_orig) = b.split_at(half);
    let (c_l, c_r) = c.split_at(half);
    let (v1_l, v1_r) = srs.vkey.a.split_at(half);
    let (v2_l, v2_r) = srs.vkey.b.split_at(half);
    let (w1_l, w1_r) = srs.wkey.a.split_at(half);
    let (w2_l, w2_r) = srs.wkey.b.split_at(half);

    // Pass 1 (3n G2 preps): prepare v1, v2, and B once to compute initial
    // commitments (com_ab, com_c), Round-0 MIPP commitments (tuc_l, tuc_r),
    // and pre-final-exp Miller accumulators for Round-0 TIPP commitments
    // ml(a_r, v_l) and ml(a_l, v_r).
    let mut pass1 = ip::miller_products::<E>(
        &[v1_l, v2_l, v1_r, v2_r, b_l, b_r_orig],
        &[
            // com_ab: e(A, v1) e(w1, B) and e(A, v2) e(w2, B)
            &[(a_l, 0), (a_r, 2), (w1_l, 4), (w1_r, 5)],
            &[(a_l, 1), (a_r, 3), (w2_l, 4), (w2_r, 5)],
            // com_c: e(C, v1) and e(C, v2)
            &[(c_l, 0), (c_r, 2)],
            &[(c_l, 1), (c_r, 3)],
            // Round-0 tuc_l = e(c_r, v_l), tuc_r = e(c_l, v_r)
            &[(c_r, 0)],
            &[(c_r, 1)],
            &[(c_l, 2)],
            &[(c_l, 3)],
            // Round-0 tab_l/tab_r v-side Miller accumulators
            &[(a_r, 0)],
            &[(a_r, 1)],
            &[(a_l, 2)],
            &[(a_l, 3)],
        ],
    )?;
    let pass1_tab_ml = pass1.split_off(8);
    let pass1_gt = ip::final_exponentiations::<E>(pass1)?;
    let com_ab = commitment::Output(pass1_gt[0], pass1_gt[1]);
    let com_c = commitment::Output(pass1_gt[2], pass1_gt[3]);
    let r0_tuc_l = commitment::Output(pass1_gt[4], pass1_gt[5]);
    let r0_tuc_r = commitment::Output(pass1_gt[6], pass1_gt[7]);

    // Derive a random scalar to perform a linear combination of proofs
    transcript.append_gt_pair(b"AB-commitment", (&com_ab.0, &com_ab.1));
    transcript.append_gt_pair(b"C-commitment", (&com_c.0, &com_c.1));
    let r = transcript.challenge_scalar(b"r-random-fiatshamir");

    // 1,r, r^2, r^3, r^4 ...
    let r_vec: Vec<E::ScalarField> = structured_scalar_power(n, &r);
    // 1,r^-1, r^-2, r^-3: powers of the single inverse r^-1
    let r_inv = structured_scalar_power(n, &r.inverse().unwrap());

    // B^{r} and w^{r^{-1}}
    let (b_r, wkey_r_inv) = rayon::join(
        || {
            if let (Some(b_bn), Some(r_bn)) = (
                crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(&b),
                crate::bn254::cast_slice::<E::ScalarField, ark_bn254::Fr>(&r_vec),
            ) {
                crate::bn254::cast_vec::<ark_bn254::G2Affine, E::G2Affine>(
                    crate::bn254::glv::scale_g2(b_bn, r_bn),
                )
                .unwrap()
            } else {
                batch_into_affine(
                    &b.par_iter()
                        .zip(r_vec.par_iter())
                        .map(|(bi, ri)| mul!(bi.into_group(), ri.clone()))
                        .collect::<Vec<_>>(),
                )
            }
        },
        || srs.wkey.scale(&r_inv),
    );
    let wkey_r_inv = wkey_r_inv?;

    let (br_l, br_r) = b_r.split_at(half);
    let (r_l, r_r) = r_vec.split_at(half);
    let (wk_l_a, wk_r_a) = wkey_r_inv.a.split_at(half);
    let (wk_l_b, wk_r_b) = wkey_r_inv.b.split_at(half);

    // Pass 2 (n G2 preps): prepare B^r once for ip_ab, Round-0 zab_l/r, and
    // the w-side Miller accumulators of Round-0 tab_l/r; run C MSMs concurrently.
    let (pass2, (agg_c, (r0_zc_l, r0_zc_r))) = rayon::join(
        || {
            ip::miller_products::<E>(
                &[br_l, br_r],
                &[
                    // ip_ab = e(A, B^r)
                    &[(a_l, 0), (a_r, 1)],
                    // Round-0 tab_l w-side: ml(wk_r.{a,b}, br_l)
                    &[(wk_r_a, 0)],
                    &[(wk_r_b, 0)],
                    // Round-0 tab_r w-side: ml(wk_l.{a,b}, br_r)
                    &[(wk_l_a, 1)],
                    &[(wk_l_b, 1)],
                    // Round-0 zab_l = e(a_r, br_l), zab_r = e(a_l, br_r)
                    &[(a_r, 0)],
                    &[(a_l, 1)],
                ],
            )
        },
        || {
            rayon::join(
                || ip::multiexponentiation::<E::G1Affine>(&c, &r_vec),
                || {
                    rayon::join(
                        || ip::multiexponentiation::<E::G1Affine>(c_r, r_l),
                        || ip::multiexponentiation::<E::G1Affine>(c_l, r_r),
                    )
                },
            )
        },
    );
    let mut pass2 = pass2?;
    for i in 0..4 {
        pass2[1 + i] *= pass1_tab_ml[i];
    }
    let pass2_gt = ip::final_exponentiations::<E>(pass2)?;
    let ip_ab = pass2_gt[0];
    let agg_c = agg_c?.into_affine();
    let round0 = RoundZeroMessages {
        tab_l: commitment::Output(pass2_gt[1], pass2_gt[2]),
        tab_r: commitment::Output(pass2_gt[3], pass2_gt[4]),
        zab_l: pass2_gt[5],
        zab_r: pass2_gt[6],
        tuc_l: r0_tuc_l,
        tuc_r: r0_tuc_r,
        zc_l: r0_zc_l?.into_affine(),
        zc_r: r0_zc_r?.into_affine(),
    };

    // we prove tipp and mipp using the same recursive loop
    let proof = prove_tipp_mipp(
        &srs,
        transcript,
        a,
        b_r,
        c,
        wkey_r_inv,
        r_vec,
        &ip_ab,
        &agg_c,
        round0,
    )?;

    Ok(AggregateProof {
        com_ab,
        com_c,
        ip_ab,
        agg_c,
        tmipp: proof,
    })
}

struct RoundZeroMessages<E: Pairing> {
    tab_l: commitment::Output<E::TargetField>,
    tab_r: commitment::Output<E::TargetField>,
    zab_l: E::TargetField,
    zab_r: E::TargetField,
    tuc_l: commitment::Output<E::TargetField>,
    tuc_r: commitment::Output<E::TargetField>,
    zc_l: E::G1Affine,
    zc_r: E::G1Affine,
}

/// Proves a TIPP relation between A and B as well as a MIPP relation with C and
/// r. Commitment keys must be of size of A, B and C. In the context of Groth16
/// aggregation, we have that B = B^r and wkey is scaled by r^{-1}. The
/// commitment key v is used to commit to A and C recursively in GIPA such that
/// only one KZG proof is needed for v. In the original paper version, since the
/// challenges of GIPA would be different, two KZG proofs would be needed.
fn prove_tipp_mipp<E: Pairing, T: Transcript<E>>(
    srs: &ProverSRS<E>,
    transcript: &mut T,
    a: Vec<E::G1Affine>,
    b: Vec<E::G2Affine>,
    c: Vec<E::G1Affine>,
    wkey: WKey<E>, // scaled key w^r^-1
    r_vec: Vec<E::ScalarField>,
    ip_ab: &<E as Pairing>::TargetField,
    agg_c: &E::G1Affine,
    round0: RoundZeroMessages<E>,
) -> Result<TippMippProof<E>, Error> {
    let r_shift = r_vec[1].clone();
    // Run GIPA
    let (proof, mut challenges, mut challenges_inv) = gipa_tipp_mipp(
        transcript,
        a,
        b,
        c,
        &srs.vkey,
        wkey,
        r_vec,
        ip_ab,
        agg_c,
        round0,
    )?;

    // Prove final commitment keys are wellformed
    // we reverse the transcript so the polynomial in kzg opening is constructed
    // correctly - the formula indicates x_{l-j}. Also for deriving KZG
    // challenge point, input must be the last challenge.
    challenges.reverse();
    challenges_inv.reverse();
    let r_inverse = r_shift.inverse().unwrap();

    let z = crate::transcript::kzg_challenge(transcript, &proof, &challenges[0]);
    // Complete KZG proofs
    par! {
        let vkey_opening = prove_commitment_v(
            &srs.h_alpha_powers_table,
            &srs.h_beta_powers_table,
            &challenges_inv,
            &z,
        ),
        let wkey_opening = prove_commitment_w(
            &srs.g_alpha_powers_table,
            &srs.g_beta_powers_table,
            &challenges,
            &r_inverse,
            &z,
        )
    };

    Ok(TippMippProof {
        gipa: proof,
        vkey_opening: vkey_opening?,
        wkey_opening: wkey_opening?,
    })
}

/// gipa_tipp_mipp peforms the recursion of the GIPA protocol for TIPP and MIPP.
/// It returns a proof containing all intermdiate committed values, as well as
/// the challenges generated necessary to do the polynomial commitment proof
/// later in TIPP.
fn gipa_tipp_mipp<E: Pairing>(
    transcript: &mut impl Transcript<E>,
    mut m_a: Vec<E::G1Affine>,
    mut m_b: Vec<E::G2Affine>,
    mut m_c: Vec<E::G1Affine>,
    initial_vkey: &VKey<E>,
    mut wkey: WKey<E>, // scaled key w^r^-1
    mut m_r: Vec<E::ScalarField>,
    ip_ab: &<E as Pairing>::TargetField,
    agg_c: &E::G1Affine,
    round0: RoundZeroMessages<E>,
) -> Result<(GipaProof<E>, Vec<E::ScalarField>, Vec<E::ScalarField>), Error> {
    let nproofs = m_a.len() as u32;
    let mut owned_vkey: Option<VKey<E>> = None;
    let mut precomputed_round0 = Some(round0);

    // storing the values for including in the proof
    let mut comms_ab = Vec::new();
    let mut comms_c = Vec::new();
    let mut z_ab = Vec::new();
    let mut z_c = Vec::new();
    let mut challenges: Vec<E::ScalarField> = Vec::new();
    let mut challenges_inv: Vec<E::ScalarField> = Vec::new();

    transcript.append_gt(b"inner-product-ab", ip_ab);
    transcript.append_g1(b"comm-c", agg_c);
    let mut c_inv: E::ScalarField = transcript.challenge_scalar(b"first-challenge");

    while m_a.len() > 1 {
        // recursive step
        // Recurse with problem of half size
        let split = m_a.len() / 2;

        let (vk_a_l, vk_a_r, vk_b_l, vk_b_r) = match &owned_vkey {
            Some(vk) => {
                let (al, ar) = vk.a.split_at(split);
                let (bl, br) = vk.b.split_at(split);
                (al, ar, bl, br)
            }
            None => {
                let (al, ar) = initial_vkey.a.split_at(split);
                let (bl, br) = initial_vkey.b.split_at(split);
                (al, ar, bl, br)
            }
        };
        let (wk_a_l, wk_a_r) = wkey.a.split_at(split);
        let (wk_b_l, wk_b_r) = wkey.b.split_at(split);

        let (tab_l, tab_r, zab_l, zab_r, tuc_l, tuc_r, zc_l, zc_r) =
            if let Some(r0) = precomputed_round0.take() {
                (
                    r0.tab_l, r0.tab_r, r0.zab_l, r0.zab_r, r0.tuc_l, r0.tuc_r, r0.zc_l, r0.zc_r,
                )
            } else {
                let (a_left, a_right) = m_a.split_at(split);
                let (b_left, b_right) = m_b.split_at(split);
                let (c_left, c_right) = m_c.split_at(split);
                let (r_left, r_right) = m_r.split_at(split);

                // See section 3.3 for paper version with equivalent names. Each v and
                // B half is prepared once for every product of the round.
                let (cross, (zc_l, zc_r)) = rayon::join(
                    || {
                        ip::pairing_products::<E>(
                            &[vk_a_l, vk_b_l, vk_a_r, vk_b_r, b_left, b_right],
                            &[
                                // TIPP part: A[n':] * v[:n'] and w[n':] * B[:n']
                                &[(a_right, 0), (wk_a_r, 4)],
                                &[(a_right, 1), (wk_b_r, 4)],
                                // A[:n'] * v[n':] and w[:n'] * B[n':]
                                &[(a_left, 2), (wk_a_l, 5)],
                                &[(a_left, 3), (wk_b_l, 5)],
                                // \prod e(A_right,B_left), \prod e(A_left,B_right)
                                &[(a_right, 4)],
                                &[(a_left, 5)],
                                // MIPP part
                                // u_l = c[n':] * v[:n']
                                &[(c_right, 0)],
                                &[(c_right, 1)],
                                // u_r = c[:n'] * v[n':]
                                &[(c_left, 2)],
                                &[(c_left, 3)],
                            ],
                        )
                    },
                    || {
                        rayon::join(
                            // z_l = c[n':] ^ r[:n']
                            || ip::multiexponentiation::<E::G1Affine>(c_right, r_left),
                            // Z_r = c[:n'] ^ r[n':]
                            || ip::multiexponentiation::<E::G1Affine>(c_left, r_right),
                        )
                    },
                );
                let cross = cross?;
                (
                    commitment::Output(cross[0], cross[1]),
                    commitment::Output(cross[2], cross[3]),
                    cross[4],
                    cross[5],
                    commitment::Output(cross[6], cross[7]),
                    commitment::Output(cross[8], cross[9]),
                    zc_l?.into_affine(),
                    zc_r?.into_affine(),
                )
            };

        // Fiat-Shamir challenge
        // combine both TIPP and MIPP transcript
        // Every cross message precedes the coin that folds it.
        transcript.append_scalar(b"c_inv", &c_inv);
        transcript.append_gt(b"zab_l", &zab_l);
        transcript.append_gt(b"zab_r", &zab_r);
        transcript.append_g1(b"zc_l", &zc_l);
        transcript.append_g1(b"zc_r", &zc_r);
        transcript.append_gt_pair(b"tab_l", (&tab_l.0, &tab_l.1));
        transcript.append_gt_pair(b"tab_r", (&tab_r.0, &tab_r.1));
        transcript.append_gt_pair(b"tuc_l", (&tuc_l.0, &tuc_l.1));
        transcript.append_gt_pair(b"tuc_r", (&tuc_r.0, &tuc_r.1));
        c_inv = transcript.challenge_scalar(b"challenge_i");

        // Opposite halves use inverse folding scalars.
        let c = c_inv.inverse().unwrap();

        // Set up values for next step of recursion concurrently; on BN254,
        // compute each round's GLV decomposition once and share it across vectors.
        let mut next_vkey_res: Option<Result<VKey<E>, Error>> = None;
        let mut next_wkey_res: Option<Result<WKey<E>, Error>> = None;
        if let (Some(c_bn), Some(c_inv_bn)) = (
            crate::bn254::cast_ref::<E::ScalarField, ark_bn254::Fr>(&c),
            crate::bn254::cast_ref::<E::ScalarField, ark_bn254::Fr>(&c_inv),
        ) {
            let g1_decomp = crate::bn254::glv::G1GlvDecomp::from_scalar(c_bn);
            let g2_decomp = crate::bn254::glv::G2GlvDecomp::from_scalar(c_inv_bn);
            let fold_g1 = |left: &[E::G1Affine], right: &[E::G1Affine]| -> Vec<E::G1Affine> {
                let l = crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(left).unwrap();
                let r =
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(right).unwrap();
                let out = crate::bn254::glv::fold_g1_with_decomp(l, r, &g1_decomp);
                crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(out).unwrap()
            };
            let fold_g2 = |left: &[E::G2Affine], right: &[E::G2Affine]| -> Vec<E::G2Affine> {
                let l = crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(left).unwrap();
                let r =
                    crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(right).unwrap();
                let out = crate::bn254::glv::fold_g2_with_decomp(l, r, &g2_decomp);
                crate::bn254::cast_vec::<ark_bn254::G2Affine, E::G2Affine>(out).unwrap()
            };

            let mut next_a = Vec::new();
            let mut next_b = Vec::new();
            let mut next_c = Vec::new();
            let mut next_vk_a = Vec::new();
            let mut next_vk_b = Vec::new();
            let mut next_wk_a = Vec::new();
            let mut next_wk_b = Vec::new();
            let (a_l, a_r) = m_a.split_at(split);
            let (b_l, b_r) = m_b.split_at(split);
            let (c_l, c_r) = m_c.split_at(split);
            let (r_left, r_right) = m_r.split_at_mut(split);

            rayon::scope(|s| {
                s.spawn(|_| next_a = fold_g1(a_l, a_r));
                s.spawn(|_| next_b = fold_g2(b_l, b_r));
                s.spawn(|_| next_c = fold_g1(c_l, c_r));
                s.spawn(|_| next_vk_a = fold_g2(vk_a_l, vk_a_r));
                s.spawn(|_| next_vk_b = fold_g2(vk_b_l, vk_b_r));
                s.spawn(|_| next_wk_a = fold_g1(wk_a_l, wk_a_r));
                s.spawn(|_| next_wk_b = fold_g1(wk_b_l, wk_b_r));
                s.spawn(|_| {
                    r_left
                        .par_iter_mut()
                        .zip(r_right.par_iter_mut())
                        .for_each(|(r_l, r_r)| {
                            r_r.mul_assign(&c_inv);
                            r_l.add_assign(r_r.clone());
                        });
                });
            });

            m_a = next_a;
            m_b = next_b;
            m_c = next_c;
            m_r.resize(split, E::ScalarField::zero());
            next_vkey_res = Some(Ok(VKey::<E> {
                a: next_vk_a,
                b: next_vk_b,
            }));
            next_wkey_res = Some(Ok(WKey::<E> {
                a: next_wk_a,
                b: next_wk_b,
            }));
        } else {
            let vk_left = VKey::<E> {
                a: vk_a_l.to_vec(),
                b: vk_b_l.to_vec(),
            };
            let vk_right = VKey::<E> {
                a: vk_a_r.to_vec(),
                b: vk_b_r.to_vec(),
            };
            let wk_left = WKey::<E> {
                a: wk_a_l.to_vec(),
                b: wk_b_l.to_vec(),
            };
            let wk_right = WKey::<E> {
                a: wk_a_r.to_vec(),
                b: wk_b_r.to_vec(),
            };
            let (r_left, r_right) = m_r.split_at_mut(split);
            rayon::scope(|s| {
                s.spawn(|_| compress(&mut m_a, split, &c));
                s.spawn(|_| compress(&mut m_b, split, &c_inv));
                s.spawn(|_| compress(&mut m_c, split, &c));
                s.spawn(|_| next_vkey_res = Some(vk_left.compress(&vk_right, &c_inv)));
                s.spawn(|_| next_wkey_res = Some(wk_left.compress(&wk_right, &c)));
                s.spawn(|_| {
                    r_left
                        .par_iter_mut()
                        .zip(r_right.par_iter_mut())
                        .for_each(|(r_l, r_r)| {
                            r_r.mul_assign(&c_inv);
                            r_l.add_assign(r_r.clone());
                        });
                });
            });
            m_r.resize(split, E::ScalarField::zero());
        }
        owned_vkey = Some(next_vkey_res.unwrap()?);
        wkey = next_wkey_res.unwrap()?;

        comms_ab.push((tab_l, tab_r));
        comms_c.push((tuc_l, tuc_r));
        z_ab.push((zab_l, zab_r));
        z_c.push((zc_l, zc_r));
        challenges.push(c);
        challenges_inv.push(c_inv);
    }

    let vkey = owned_vkey.expect("at least one GIPA round for n >= 2");
    assert!(m_a.len() == 1 && m_b.len() == 1);
    assert!(m_c.len() == 1 && m_r.len() == 1);
    assert!(vkey.a.len() == 1 && vkey.b.len() == 1);
    assert!(wkey.a.len() == 1 && wkey.b.len() == 1);

    let (final_a, final_b, final_c) = (m_a[0], m_b[0], m_c[0]);
    let (final_vkey, final_wkey) = (vkey.first(), wkey.first());

    Ok((
        GipaProof {
            nproofs,
            comms_ab,
            comms_c,
            z_ab,
            z_c,
            final_a,
            final_b,
            final_c,
            final_vkey,
            final_wkey,
        },
        challenges,
        challenges_inv,
    ))
}

fn prove_commitment_v<G: AffineRepr>(
    srs_powers_alpha_table: &[G],
    srs_powers_beta_table: &[G],
    transcript: &[G::ScalarField],
    kzg_challenge: &G::ScalarField,
) -> Result<KZGOpening<G>, Error> {
    // f_v
    let vkey_poly = DensePolynomial::from_coefficients_vec(
        polynomial_coefficients_from_transcript(transcript, &G::ScalarField::one()),
    );

    // f_v(z)
    let vkey_poly_z = polynomial_evaluation_product_form_from_transcript(
        &transcript,
        kzg_challenge,
        &G::ScalarField::one(),
    );
    create_kzg_opening(
        srs_powers_alpha_table,
        srs_powers_beta_table,
        vkey_poly,
        vkey_poly_z,
        kzg_challenge,
    )
}

fn prove_commitment_w<G: AffineRepr>(
    srs_powers_alpha_table: &[G],
    srs_powers_beta_table: &[G],
    transcript: &[G::ScalarField],
    r_shift: &G::ScalarField,
    kzg_challenge: &G::ScalarField,
) -> Result<KZGOpening<G>, Error> {
    let (fw, fwz) = w_polynomial(transcript, r_shift, kzg_challenge);
    create_kzg_opening(
        srs_powers_alpha_table,
        srs_powers_beta_table,
        DensePolynomial::from_coefficients_vec(fw),
        fwz,
        kzg_challenge,
    )
}

/// Returns the coefficients of f_w(X) = X^n f(X), where f(X) = \prod (1 + x (rX)^{2^j})
/// has n coefficients, together with its value f_w(z) = z^n f(z).
fn w_polynomial<F: Field>(transcript: &[F], r_shift: &F, z: &F) -> (Vec<F>, F) {
    // this computes f(X) = \prod (1 + x (rX)^{2^j})
    let mut fcoeffs = polynomial_coefficients_from_transcript(transcript, r_shift);
    // this computes f_w(X) = X^n * f(X) - it shifts all n coefficients by n
    let n = fcoeffs.len();
    let mut fwcoeffs = vec![F::zero(); n];
    fwcoeffs.append(&mut fcoeffs);

    par! {
        // this computes f(z)
        let fz = polynomial_evaluation_product_form_from_transcript(transcript, z, r_shift),
        // this computes the "shift" z^n
        let zn = z.pow(&[n as u64])
    };
    (fwcoeffs, fz * zn)
}

/// Returns the KZG opening proof for the given commitment key. Specifically, it
/// returns $g^{f(alpha) - f(z) / (alpha - z)}$ for $a$ and $b$, and rejects a
/// claimed f(z) that is not the polynomial's value.
fn create_kzg_opening<G: AffineRepr>(
    srs_powers_alpha_table: &[G], // h^alpha^i
    srs_powers_beta_table: &[G],  // h^beta^i
    poly: DensePolynomial<G::ScalarField>,
    eval_poly: G::ScalarField,
    kzg_challenge: &G::ScalarField,
) -> Result<KZGOpening<G>, Error> {
    let mut neg_kzg_challenge = *kzg_challenge;
    neg_kzg_challenge = neg_kzg_challenge.neg();

    if poly.coeffs().len() != srs_powers_alpha_table.len() {
        return Err(Error::InvalidSRS(
            format!(
                "SRS len {} != coefficients len {}",
                srs_powers_alpha_table.len(),
                poly.coeffs().len(),
            )
            .to_string(),
        ));
    }

    // f(X) - f(z) = (X - z) q(X) + rem; rem = 0 exactly when eval_poly = f(z)
    let numerator = &poly - &DensePolynomial::from_coefficients_vec(vec![eval_poly]);
    let divisor =
        DensePolynomial::from_coefficients_vec(vec![neg_kzg_challenge, G::ScalarField::one()]);
    let (quotient_polynomial, remainder) = DenseOrSparsePolynomial::from(numerator)
        .divide_with_q_and_r(&divisor.into())
        .expect("nonzero linear divisor");
    if !remainder.is_zero() {
        return Err(Error::InvalidProof(
            "KZG evaluation leaves a nonzero remainder".to_string(),
        ));
    }

    let mut quotient_polynomial_coeffs = quotient_polynomial.coeffs;
    quotient_polynomial_coeffs.resize(srs_powers_alpha_table.len(), <G::ScalarField>::zero());

    assert_eq!(
        quotient_polynomial_coeffs.len(),
        srs_powers_alpha_table.len()
    );
    assert_eq!(
        quotient_polynomial_coeffs.len(),
        srs_powers_beta_table.len()
    );

    // we do one proof over h^a and one proof over h^b (or g^a and g^b depending
    // on the curve we are on). that's the extra cost of the commitment scheme
    // used which is compatible with Groth16 CRS insteaf of the original paper
    // of Bunz'19
    let (a, b) = rayon::join(
        || {
            VariableBaseMSM::msm(&srs_powers_alpha_table, &quotient_polynomial_coeffs)
                .expect("msm for a failed!")
        },
        || {
            VariableBaseMSM::msm(&srs_powers_beta_table, &quotient_polynomial_coeffs)
                .expect("msm for b failed!")
        },
    );
    Ok(KZGOpening::new_from_proj(a, b))
}

/// It returns the evaluation of the polynomial $\prod (1 + x_{l-j}(rX)^{2j}$ at
/// the point z, where transcript contains the reversed order of all challenges (the x).
/// THe challenges must be in reversed order for the correct evaluation of the
/// polynomial in O(logn)
pub(super) fn polynomial_evaluation_product_form_from_transcript<F: Field>(
    transcript: &[F],
    z: &F,
    r_shift: &F,
) -> F {
    // this is the term (rz) that will get squared at each step to produce the
    // $(rz)^{2j}$ of the formula
    let mut power_zr = *z;
    power_zr.mul_assign(r_shift);

    let one = F::one();

    let mut res = one + transcript[0] * &power_zr;
    for x in &transcript[1..] {
        power_zr = power_zr.square();
        res.mul_assign(one + *x * &power_zr);
    }

    res
}

// Compute the coefficients of the polynomial $\prod_{j=0}^{l-1} (1 + x_{l-j}(rX)^{2j})$
// It writes the n = 2^l coefficients directly with a constant number of
// multiplications each (linear in n); here is an example with 2 challenges:
//
//     We wish to compute $(1+x_1ra)(1+x_0(ra)^2) = 1 +  x_1ra + x_0(ra)^2 + x_0x_1(ra)^3$
//     Algorithm: $c_{-1} = [1]$; $c_j = c_{i-1} \| (x_{l-j} * c_{i-1})$; $r = r*r$
//     $c_0 = c_{-1} \| (x_1 * r * c_{-1}) = [1] \| [rx_1] = [1, rx_1]$, $r = r^2$
//     $c_1 = c_0 \| (x_0 * r^2c_0) = [1, rx_1] \| [x_0r^2, x_0x_1r^3] = [1, x_1r, x_0r^2, x_0x_1r^3]$
//     which is equivalent to $f(a) = 1 + x_1ra + x_0(ra)^2 + x_0x_1r^2a^3$
//
// This method expects the coefficients in reverse order so transcript[i] =
// x_{l-j}.
// f(Y) = \prod (1 + x_{l-j-1} (r_shiftY)^{2^j})
fn polynomial_coefficients_from_transcript<F: Field>(transcript: &[F], r_shift: &F) -> Vec<F> {
    let mut coefficients = vec![F::one()];
    let mut power_2_r = *r_shift;

    for (i, x) in transcript.iter().enumerate() {
        let n = coefficients.len();
        if i > 0 {
            power_2_r = power_2_r.square();
        }
        for j in 0..n {
            let coeff = coefficients[j] * &(*x * &power_2_r);
            coefficients.push(coeff);
        }
    }

    coefficients
}

#[cfg(test)]
mod independent_quotient_regression {
    use super::*;
    use ark_bn254::{Bn254, Fr, G1Affine};
    use ark_ff::{One, PrimeField, Zero};

    #[test]
    fn w_opening_uses_the_shifted_polynomial_and_its_value() {
        let srs = crate::srs::GenericSRS::<Bn254>::read(
            include_bytes!("../tests/data/merlin/srs.bin").as_slice(),
        )
        .unwrap();
        let chronological = [Fr::from(7u64), Fr::from(3u64)];
        let reversed = [chronological[1], chronological[0]];
        let shift = Fr::from(11u64);
        // Independent multiplication by each sparse factor, chronological exponents 2,1.
        let mut coefficients = vec![Fr::one()];
        for (j, coin) in chronological.iter().enumerate() {
            let exponent = 1 << (chronological.len() - 1 - j);
            let mut next = vec![Fr::zero(); coefficients.len() + exponent];
            for (i, a) in coefficients.iter().enumerate() {
                next[i] += a;
                next[i + exponent] += *a * coin * shift.pow([exponent as u64]);
            }
            coefficients = next;
        }
        assert_eq!(
            polynomial_coefficients_from_transcript(&reversed, &shift),
            coefficients
        );
        let n = coefficients.len();
        let mut full = vec![Fr::zero(); n];
        full.extend(&coefficients);
        let eval = |a: &[Fr], z: Fr| a.iter().rev().fold(Fr::zero(), |s, c| s * z + c);
        let generic = Fr::from_le_bytes_mod_order(b"generic point for the w opening");
        for z in [Fr::zero(), Fr::one(), -Fr::one(), Fr::from(19u64), generic] {
            let correct = eval(&full, z);
            assert_eq!(correct, z.pow([n as u64]) * eval(&coefficients, z));
            assert_eq!(w_polynomial(&reversed, &shift, &z), (full.clone(), correct));
            let mut quotient = vec![Fr::zero(); full.len() - 1];
            for i in (1..full.len()).rev() {
                quotient[i - 1] = full[i]
                    + if i < quotient.len() {
                        z * quotient[i]
                    } else {
                        Fr::zero()
                    };
            }
            for t in [Fr::zero(), Fr::one(), z, Fr::from(29u64)] {
                assert_eq!(eval(&full, t) - correct, (t - z) * eval(&quotient, t));
            }
            let actual = prove_commitment_w::<G1Affine>(
                &srs.g_alpha_powers[..2 * n],
                &srs.g_beta_powers[..2 * n],
                &reversed,
                &shift,
                &z,
            )
            .unwrap();
            quotient.push(Fr::zero());
            let expected_a = <Bn254 as Pairing>::G1::msm(&srs.g_alpha_powers[..2 * n], &quotient)
                .unwrap()
                .into_affine();
            let expected_b = <Bn254 as Pairing>::G1::msm(&srs.g_beta_powers[..2 * n], &quotient)
                .unwrap()
                .into_affine();
            assert_eq!((actual.0, actual.1), (expected_a, expected_b));
        }
        // The value shifted by the table length 2n instead of n is not f_w(z).
        let shifted_twice = generic.pow([(2 * n) as u64]) * eval(&coefficients, generic);
        assert_ne!(shifted_twice, eval(&full, generic));
        assert!(create_kzg_opening::<G1Affine>(
            &srs.g_alpha_powers[..2 * n],
            &srs.g_beta_powers[..2 * n],
            DensePolynomial::from_coefficients_vec(full.clone()),
            shifted_twice,
            &generic,
        )
        .is_err());
    }

    #[test]
    fn kzg_opening_requires_the_claimed_evaluation() {
        let srs = crate::srs::GenericSRS::<Bn254>::read(
            include_bytes!("../tests/data/merlin/srs.bin").as_slice(),
        )
        .unwrap();
        let coefficients = [5u64, 0, 3, 8].map(Fr::from).to_vec();
        let eval = |z: Fr| coefficients.iter().rev().fold(Fr::zero(), |s, c| s * z + c);
        let open = |value: Fr, z: Fr| {
            create_kzg_opening::<G1Affine>(
                &srs.g_alpha_powers[..4],
                &srs.g_beta_powers[..4],
                DensePolynomial::from_coefficients_vec(coefficients.clone()),
                value,
                &z,
            )
        };
        for z in [Fr::zero(), Fr::one(), -Fr::one(), Fr::from(19u64)] {
            assert!(open(eval(z), z).is_ok());
            for wrong in [eval(z) + Fr::one(), Fr::from(41u64)] {
                assert!(
                    matches!(open(wrong, z), Err(Error::InvalidProof(_))),
                    "accepted a value that is not f(z)"
                );
            }
        }
    }
}

#[cfg(test)]
mod operation_counts {
    use super::*;
    use crate::ip::{FINAL_EXPONENTIATIONS, PREPARED_G2};
    use ark_bn254::{Bn254, G1Projective, G2Projective};
    use ark_std::UniformRand;
    use rand_core::SeedableRng;

    #[test]
    fn aggregate_prepares_each_g2_input_once_per_pass_and_exponentiates_each_output_once() {
        let (n, rounds) = (16, 4);
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(5);
        let (ps, _) = crate::srs::setup_fake_srs::<Bn254, _>(&mut rng, n).specialize(n);
        let proofs = (0..n)
            .map(|_| Proof::<Bn254> {
                a: G1Projective::rand(&mut rng).into_affine(),
                b: G2Projective::rand(&mut rng).into_affine(),
                c: G1Projective::rand(&mut rng).into_affine(),
            })
            .collect::<Vec<_>>();
        // A one-thread pool keeps every pairing on the thread that reads the counters.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let (prepared, exponentiations) = pool.install(|| {
            PREPARED_G2.with(|c| c.set(0));
            FINAL_EXPONENTIATIONS.with(|c| c.set(0));
            let mut t = crate::transcript::new_merlin_transcript(b"operation counts");
            aggregate_proofs(&ps, &mut t, &proofs).unwrap();
            (
                PREPARED_G2.with(|c| c.get()),
                FINAL_EXPONENTIATIONS.with(|c| c.get()),
            )
        });
        // Pass 1 prepares v1, v2, and B (3n); Pass 2 prepares B^r once for ip_ab and
        // Round-0 (n); Rounds 1..rounds prepare their folded v and B halves (3n - 6).
        assert_eq!(prepared, 3 * n + n + 6 * (n / 2 - 1));
        assert_eq!(prepared, 7 * n - 6);
        // Four commitment outputs and Z_AB, then T/U of both pair commitments, both
        // Z_AB and both single commitments per round.
        assert_eq!(exponentiations, 4 + 1 + 10 * rounds);
    }
}
