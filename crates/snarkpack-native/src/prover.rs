use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup};
use ark_ff::{Field, One};
use ark_groth16::Proof;
use ark_std::Zero;

use rayon::prelude::*;
use std::ops::MulAssign;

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

/// Result of GPU-validated BN254 aggregation (`aggregate_proofs_bn254_validated`).
#[cfg(feature = "gpu")]
pub enum ValidatedAggResult<E: Pairing> {
    Ok(AggregateProof<E>),
    InvalidProof(usize),
}

/// GPU-resident BN254 Groth16 proof aggregation that validates `(a, b, c)` once
/// during session upload and keeps all proof & SRS arrays GPU-resident through
/// Pass 1, scaling, Pass 2, and GIPA rounds down to `GPU_SESSION_CPU_TAIL`.
#[cfg(feature = "gpu")]
pub fn aggregate_proofs_bn254_validated<T: Transcript<ark_bn254::Bn254>>(
    srs: &ProverSRS<ark_bn254::Bn254>,
    transcript: &mut T,
    a: &[ark_bn254::G1Affine],
    b: &[ark_bn254::G2Affine],
    c: &[ark_bn254::G1Affine],
) -> Result<ValidatedAggResult<ark_bn254::Bn254>, Error> {
    let n = a.len();
    if n < 2 || b.len() != n || c.len() != n {
        return Err(Error::InvalidProof("invalid proof size < 2".to_string()));
    }
    if !n.is_power_of_two() {
        return Err(Error::InvalidProof(
            "invalid proof size: not power of two".to_string(),
        ));
    }
    if !srs.has_correct_len(n) {
        return Err(Error::InvalidSRS("SRS len != proofs len".to_string()));
    }
    let _gpu_workspace_guard = ip::gpu_accel::WorkspaceGuard(true);
    aggregate_proofs_gpu_session::<ark_bn254::Bn254, T>(srs, transcript, a, b, c, true)
}

#[cfg(feature = "gpu")]
fn aggregate_proofs_gpu_session<E: Pairing, T: Transcript<E>>(
    srs: &ProverSRS<E>,
    transcript: &mut T,
    a: &[E::G1Affine],
    b: &[E::G2Affine],
    c: &[E::G1Affine],
    validate_proofs: bool,
) -> Result<ValidatedAggResult<E>, Error> {
    let n = a.len();
    let half = n / 2;

    let a_bn = crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(a).unwrap();
    let b_bn = crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(b).unwrap();
    let c_bn = crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(c).unwrap();
    let v1_bn = crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(&srs.vkey.a).unwrap();
    let v2_bn = crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(&srs.vkey.b).unwrap();
    let w1_bn = crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(&srs.wkey.a).unwrap();
    let w2_bn = crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(&srs.wkey.b).unwrap();

    let mut session = match ip::gpu_accel::GipaSession::create(
        a_bn,
        b_bn,
        c_bn,
        v1_bn,
        v2_bn,
        w1_bn,
        w2_bn,
        validate_proofs,
    )? {
        ip::gpu_accel::SessionCreateResult::Ready(s) => s,
        ip::gpu_accel::SessionCreateResult::InvalidProof(idx) => {
            return Ok(ValidatedAggResult::InvalidProof(idx));
        }
    };

    // Pass 1 on GPU-resident proof & SRS arrays.
    let pass1_bn = session.pass1()?;
    let mut pass1 = crate::bn254::cast_vec::<ark_bn254::Fq12, E::TargetField>(pass1_bn).unwrap();
    let pass1_tab_ml = pass1.split_off(8);
    let pass1_gt = ip::final_exponentiations::<E>(pass1)?;
    let com_ab = commitment::Output(pass1_gt[0], pass1_gt[1]);
    let com_c = commitment::Output(pass1_gt[2], pass1_gt[3]);
    let r0_tuc_l = commitment::Output(pass1_gt[4], pass1_gt[5]);
    let r0_tuc_r = commitment::Output(pass1_gt[6], pass1_gt[7]);

    transcript.append_gt_pair(b"AB-commitment", (&com_ab.0, &com_ab.1));
    transcript.append_gt_pair(b"C-commitment", (&com_c.0, &com_c.1));
    let r = transcript.challenge_scalar(b"r-random-fiatshamir");

    let r_inv_scalar = r
        .inverse()
        .ok_or_else(|| Error::InvalidProof("zero transcript challenge".into()))?;
    let (r_vec, r_inv): (Vec<E::ScalarField>, Vec<E::ScalarField>) = rayon::join(
        || structured_scalar_power(n, &r),
        || structured_scalar_power(n, &r_inv_scalar),
    );

    // Scale B^r || w^{r^{-1}} on 2 GPU streams and cache r_vec[..half] on GPU.
    let r_vec_bn = crate::bn254::cast_slice::<E::ScalarField, ark_bn254::Fr>(&r_vec).unwrap();
    let r_inv_bn = crate::bn254::cast_slice::<E::ScalarField, ark_bn254::Fr>(&r_inv).unwrap();
    session.scale(r_vec_bn, r_inv_bn)?;

    // Pass 2: 7 Miller products || paired G1 MSM (s_l, s_r) on 2 GPU streams.
    let (pass2_bn, s_l_bn, s_r_bn) = session.pass2()?;
    let mut pass2 = crate::bn254::cast_vec::<ark_bn254::Fq12, E::TargetField>(pass2_bn).unwrap();
    for i in 0..4 {
        pass2[1 + i] *= pass1_tab_ml[i];
    }
    let pass2_gt = ip::final_exponentiations::<E>(pass2)?;
    let ip_ab = pass2_gt[0];

    let s_l = *crate::bn254::cast_ref::<ark_bn254::G1Projective, E::G1>(&s_l_bn).unwrap();
    let s_r = *crate::bn254::cast_ref::<ark_bn254::G1Projective, E::G1>(&s_r_bn).unwrap();
    let r_half = r_vec[half];
    let mut s_r_shifted = s_r;
    s_r_shifted.mul_assign(r_half);
    let agg_c = (s_l + s_r_shifted).into_affine();
    let r0_zc_l = s_r.into_affine();
    let mut r0_zc_r_proj = s_l;
    r0_zc_r_proj.mul_assign(r_half);
    let r0_zc_r = r0_zc_r_proj.into_affine();

    let mut precomputed_round0 = Some(RoundZeroMessages {
        tab_l: commitment::Output(pass2_gt[1], pass2_gt[2]),
        tab_r: commitment::Output(pass2_gt[3], pass2_gt[4]),
        zab_l: pass2_gt[5],
        zab_r: pass2_gt[6],
        tuc_l: r0_tuc_l,
        tuc_r: r0_tuc_r,
        zc_l: r0_zc_l,
        zc_r: r0_zc_r,
    });

    // Begin GIPA protocol on GPU-resident session until cur_len <= GPU_SESSION_CPU_TAIL.
    let nproofs = n as u32;
    let mut comms_ab = Vec::new();
    let mut comms_c = Vec::new();
    let mut z_ab = Vec::new();
    let mut z_c = Vec::new();
    let mut challenges: Vec<E::ScalarField> = Vec::new();
    let mut challenges_inv: Vec<E::ScalarField> = Vec::new();
    let mut r_scale = E::ScalarField::one();

    transcript.append_gt(b"inner-product-ab", &ip_ab);
    transcript.append_g1(b"comm-c", &agg_c);
    let mut c_inv: E::ScalarField = transcript.challenge_scalar(b"first-challenge");

    while session.cur_len() > ip::gpu_accel::GPU_SESSION_CPU_TAIL {
        let split = session.cur_len() / 2;
        let (tab_l, tab_r, zab_l, zab_r, tuc_l, tuc_r, zc_l, zc_r) =
            if let Some(r0) = precomputed_round0.take() {
                (
                    r0.tab_l, r0.tab_r, r0.zab_l, r0.zab_r, r0.tuc_l, r0.tuc_r, r0.zc_l, r0.zc_r,
                )
            } else {
                let (ml10_bn, raw_l_bn, raw_r_bn) = session.gipa_round()?;
                let ml10 =
                    crate::bn254::cast_vec::<ark_bn254::Fq12, E::TargetField>(ml10_bn).unwrap();
                let cross = ip::final_exponentiations::<E>(ml10)?;
                let raw_l =
                    *crate::bn254::cast_ref::<ark_bn254::G1Projective, E::G1>(&raw_l_bn).unwrap();
                let raw_r =
                    *crate::bn254::cast_ref::<ark_bn254::G1Projective, E::G1>(&raw_r_bn).unwrap();
                let mut zc_l_proj = raw_r;
                zc_l_proj.mul_assign(r_scale);
                let mut zc_r_proj = raw_l;
                zc_r_proj.mul_assign(r_scale * r_vec[split]);
                (
                    commitment::Output(cross[0], cross[1]),
                    commitment::Output(cross[2], cross[3]),
                    cross[4],
                    cross[5],
                    commitment::Output(cross[6], cross[7]),
                    commitment::Output(cross[8], cross[9]),
                    zc_l_proj.into_affine(),
                    zc_r_proj.into_affine(),
                )
            };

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

        let c = c_inv
            .inverse()
            .ok_or_else(|| Error::InvalidProof("zero transcript challenge".into()))?;

        let c_bn = crate::bn254::cast_ref::<E::ScalarField, ark_bn254::Fr>(&c).unwrap();
        let c_inv_bn = crate::bn254::cast_ref::<E::ScalarField, ark_bn254::Fr>(&c_inv).unwrap();
        session.fold(c_bn, c_inv_bn)?;
        r_scale *= E::ScalarField::one() + c_inv * r_vec[split];

        comms_ab.push((tab_l, tab_r));
        comms_c.push((tuc_l, tuc_r));
        z_ab.push((zab_l, zab_r));
        z_c.push((zc_l, zc_r));
        challenges.push(c);
        challenges_inv.push(c_inv);
    }

    // Download small tail (<= 64 points) and release session VRAM before KZG openings.
    let (dl_a, dl_b, dl_c, dl_v1, dl_v2, dl_w1, dl_w2) = session.download()?;
    drop(session);

    let m_a = crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(dl_a).unwrap();
    let m_b = crate::bn254::cast_vec::<ark_bn254::G2Affine, E::G2Affine>(dl_b).unwrap();
    let m_c = crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(dl_c).unwrap();
    let owned_vkey = Some(VKey::<E> {
        a: crate::bn254::cast_vec::<ark_bn254::G2Affine, E::G2Affine>(dl_v1).unwrap(),
        b: crate::bn254::cast_vec::<ark_bn254::G2Affine, E::G2Affine>(dl_v2).unwrap(),
    });
    let wkey = WKey::<E> {
        a: crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(dl_w1).unwrap(),
        b: crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(dl_w2).unwrap(),
    };

    let (gipa_proof, mut challenges, mut challenges_inv) = gipa_run_rounds(
        transcript,
        nproofs,
        m_a,
        m_b,
        m_c,
        &srs.vkey,
        owned_vkey,
        wkey,
        &r_vec,
        r_scale,
        c_inv,
        precomputed_round0,
        comms_ab,
        comms_c,
        z_ab,
        z_c,
        challenges,
        challenges_inv,
    )?;

    challenges.reverse();
    challenges_inv.reverse();
    let r_inverse = r_vec[1]
        .inverse()
        .ok_or_else(|| Error::InvalidProof("zero transcript challenge".into()))?;

    let z = crate::transcript::kzg_challenge(transcript, &gipa_proof, &challenges[0]);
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

    Ok(ValidatedAggResult::Ok(AggregateProof {
        com_ab,
        com_c,
        ip_ab,
        agg_c,
        tmipp: TippMippProof {
            gipa: gipa_proof,
            vkey_opening: vkey_opening?,
            wkey_opening: wkey_opening?,
        },
    }))
}

fn multiexponentiation_pair<G: AffineRepr>(
    bases_a: &[G],
    bases_b: &[G],
    scalars: &[G::ScalarField],
) -> Result<(G::Group, G::Group), Error> {
    if bases_a.len() != scalars.len() || bases_b.len() != scalars.len() {
        return Err(Error::InvalidPairing);
    }
    #[cfg(feature = "gpu")]
    if bases_a.len() >= ip::gpu_accel::GPU_MSM_THRESHOLD && ip::gpu_accel::device_available() {
        if let (Some(aa), Some(ab), Some(sc)) = (
            crate::bn254::cast_slice::<G, ark_bn254::G1Affine>(bases_a),
            crate::bn254::cast_slice::<G, ark_bn254::G1Affine>(bases_b),
            crate::bn254::cast_slice::<G::ScalarField, ark_bn254::Fr>(scalars),
        ) {
            let (a, b) = ip::gpu_accel::msm_g1_pair(aa, ab, sc)?;
            let a = *crate::bn254::cast_ref::<ark_bn254::G1Projective, G::Group>(&a).unwrap();
            let b = *crate::bn254::cast_ref::<ark_bn254::G1Projective, G::Group>(&b).unwrap();
            return Ok((a, b));
        }
        if let (Some(aa), Some(ab), Some(sc)) = (
            crate::bn254::cast_slice::<G, ark_bn254::G2Affine>(bases_a),
            crate::bn254::cast_slice::<G, ark_bn254::G2Affine>(bases_b),
            crate::bn254::cast_slice::<G::ScalarField, ark_bn254::Fr>(scalars),
        ) {
            let (a, b) = ip::gpu_accel::msm_g2_pair(aa, ab, sc)?;
            let a = *crate::bn254::cast_ref::<ark_bn254::G2Projective, G::Group>(&a).unwrap();
            let b = *crate::bn254::cast_ref::<ark_bn254::G2Projective, G::Group>(&b).unwrap();
            return Ok((a, b));
        }
    }
    Ok(crate::bn254::msm::msm_pair(bases_a, bases_b, scalars))
}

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
    #[cfg(feature = "gpu")]
    let _gpu_workspace_guard = ip::gpu_accel::WorkspaceGuard(
        std::any::TypeId::of::<E>() == std::any::TypeId::of::<ark_bn254::Bn254>()
            && proofs.len() >= ip::gpu_accel::GPU_PAIRING_THRESHOLD
            && ip::gpu_accel::device_available(),
    );
    // We first commit to A B and C - these commitments are what the verifier
    // will use later to verify the TIPP and MIPP proofs
    let (a, (b, c)) = if proofs.len() >= 256 {
        rayon::join(
            || proofs.par_iter().map(|proof| proof.a).collect::<Vec<_>>(),
            || {
                rayon::join(
                    || proofs.par_iter().map(|proof| proof.b).collect::<Vec<_>>(),
                    || proofs.par_iter().map(|proof| proof.c).collect::<Vec<_>>(),
                )
            },
        )
    } else {
        (
            proofs.iter().map(|proof| proof.a).collect::<Vec<_>>(),
            (
                proofs.iter().map(|proof| proof.b).collect::<Vec<_>>(),
                proofs.iter().map(|proof| proof.c).collect::<Vec<_>>(),
            ),
        )
    };

    #[cfg(feature = "gpu")]
    if std::any::TypeId::of::<E>() == std::any::TypeId::of::<ark_bn254::Bn254>()
        && proofs.len() >= ip::gpu_accel::GPU_SESSION_THRESHOLD
        && ip::gpu_accel::device_available()
    {
        return match aggregate_proofs_gpu_session::<E, T>(srs, transcript, &a, &b, &c, false)? {
            ValidatedAggResult::Ok(proof) => Ok(proof),
            ValidatedAggResult::InvalidProof(_) => {
                unreachable!("validate_proofs is false in aggregate_proofs")
            }
        };
    }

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

    // 1,r, r^2, ... and 1,r^-1, r^-2, ... computed concurrently in parallel chunks.
    let r_inv_scalar = r
        .inverse()
        .ok_or_else(|| Error::InvalidProof("zero transcript challenge".into()))?;
    let (r_vec, r_inv): (Vec<E::ScalarField>, Vec<E::ScalarField>) = rayon::join(
        || structured_scalar_power(n, &r),
        || structured_scalar_power(n, &r_inv_scalar),
    );

    // B^{r} and w^{r^{-1}}
    let (b_r, wkey_r_inv): (Result<Vec<E::G2Affine>, Error>, Result<WKey<E>, Error>) = rayon::join(
        || {
            if let (Some(b_bn), Some(r_bn)) = (
                crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(&b),
                crate::bn254::cast_slice::<E::ScalarField, ark_bn254::Fr>(&r_vec),
            ) {
                #[cfg(feature = "gpu")]
                if b_bn.len() >= ip::gpu_accel::GPU_SCALE_THRESHOLD
                    && ip::gpu_accel::device_available()
                {
                    let scaled = ip::gpu_accel::scale_g2(b_bn, r_bn)?;
                    return Ok(crate::bn254::cast_vec::<ark_bn254::G2Affine, E::G2Affine>(scaled)
                        .unwrap());
                }
                Ok(crate::bn254::cast_vec::<ark_bn254::G2Affine, E::G2Affine>(
                    crate::bn254::glv::scale_g2(b_bn, r_bn),
                )
                .unwrap())
            } else {
                Ok(batch_into_affine(
                    &b.par_iter()
                        .zip(r_vec.par_iter())
                        .map(|(bi, ri)| mul!(bi.into_group(), ri.clone()))
                        .collect::<Vec<_>>(),
                ))
            }
        },
        || {
            #[cfg(feature = "gpu")]
            if srs.wkey.a.len() >= ip::gpu_accel::GPU_SCALE_THRESHOLD
                && ip::gpu_accel::device_available()
            {
                if let (Some(wa), Some(wb), Some(r_inv_bn)) = (
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(&srs.wkey.a),
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(&srs.wkey.b),
                    crate::bn254::cast_slice::<E::ScalarField, ark_bn254::Fr>(&r_inv),
                ) {
                    let (out_a, out_b) = ip::gpu_accel::scale_g1_pair(wa, wb, r_inv_bn)?;
                    return Ok(WKey::<E> {
                        a: crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(out_a)
                            .unwrap(),
                        b: crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(out_b)
                            .unwrap(),
                    });
                }
            }
            srs.wkey.scale(&r_inv)
        },
    );
    let b_r = b_r?;
    let wkey_r_inv = wkey_r_inv?;

    let (br_l, br_r) = b_r.split_at(half);
    let r_l = &r_vec[..half];
    let (wk_l_a, wk_r_a) = wkey_r_inv.a.split_at(half);
    let (wk_l_b, wk_r_b) = wkey_r_inv.b.split_at(half);

    // Pass 2 (n G2 preps): prepare B^r once for ip_ab, Round-0 zab_l/r, and
    // the w-side Miller accumulators of Round-0 tab_l/r; exploit r_r = r^{half} * r_l
    // so agg_c, r0_zc_l, and r0_zc_r all come from ONE paired MSM of length n/2.
    let (pass2, c_pair) = rayon::join(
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
        || multiexponentiation_pair::<E::G1Affine>(c_l, c_r, r_l),
    );
    let mut pass2 = pass2?;
    for i in 0..4 {
        pass2[1 + i] *= pass1_tab_ml[i];
    }
    let pass2_gt = ip::final_exponentiations::<E>(pass2)?;
    let ip_ab = pass2_gt[0];
    let (s_l, s_r) = c_pair?;
    let r_half = r_vec[half];
    let mut s_r_shifted = s_r;
    s_r_shifted.mul_assign(r_half);
    let agg_c = (s_l + s_r_shifted).into_affine();
    let r0_zc_l = s_r.into_affine();
    let mut r0_zc_r_proj = s_l;
    r0_zc_r_proj.mul_assign(r_half);
    let r0_zc_r = r0_zc_r_proj.into_affine();
    let round0 = RoundZeroMessages {
        tab_l: commitment::Output(pass2_gt[1], pass2_gt[2]),
        tab_r: commitment::Output(pass2_gt[3], pass2_gt[4]),
        zab_l: pass2_gt[5],
        zab_r: pass2_gt[6],
        tuc_l: r0_tuc_l,
        tuc_r: r0_tuc_r,
        zc_l: r0_zc_l,
        zc_r: r0_zc_r,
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
    let r_inverse = r_shift
        .inverse()
        .ok_or_else(|| Error::InvalidProof("zero transcript challenge".into()))?;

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

/// gipa_tipp_mipp performs the recursion of the GIPA protocol for TIPP and MIPP.
/// It returns a proof containing all intermediate committed values, as well as
/// the challenges generated necessary to do the polynomial commitment proof
/// later in TIPP.
#[allow(clippy::too_many_arguments)]
fn gipa_tipp_mipp<E: Pairing>(
    transcript: &mut impl Transcript<E>,
    m_a: Vec<E::G1Affine>,
    m_b: Vec<E::G2Affine>,
    m_c: Vec<E::G1Affine>,
    initial_vkey: &VKey<E>,
    wkey: WKey<E>, // scaled key w^r^-1
    r_orig: Vec<E::ScalarField>,
    ip_ab: &<E as Pairing>::TargetField,
    agg_c: &E::G1Affine,
    round0: RoundZeroMessages<E>,
) -> Result<(GipaProof<E>, Vec<E::ScalarField>, Vec<E::ScalarField>), Error> {
    let nproofs = m_a.len() as u32;
    transcript.append_gt(b"inner-product-ab", ip_ab);
    transcript.append_g1(b"comm-c", agg_c);
    let c_inv: E::ScalarField = transcript.challenge_scalar(b"first-challenge");

    gipa_run_rounds(
        transcript,
        nproofs,
        m_a,
        m_b,
        m_c,
        initial_vkey,
        None,
        wkey,
        &r_orig,
        E::ScalarField::one(),
        c_inv,
        Some(round0),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn gipa_run_rounds<E: Pairing>(
    transcript: &mut impl Transcript<E>,
    nproofs: u32,
    mut m_a: Vec<E::G1Affine>,
    mut m_b: Vec<E::G2Affine>,
    mut m_c: Vec<E::G1Affine>,
    initial_vkey: &VKey<E>,
    mut owned_vkey: Option<VKey<E>>,
    mut wkey: WKey<E>, // scaled key w^r^-1
    r_orig: &[E::ScalarField],
    mut r_scale: E::ScalarField,
    mut c_inv: E::ScalarField,
    mut precomputed_round0: Option<RoundZeroMessages<E>>,
    mut comms_ab: Vec<(
        commitment::Output<E::TargetField>,
        commitment::Output<E::TargetField>,
    )>,
    mut comms_c: Vec<(
        commitment::Output<E::TargetField>,
        commitment::Output<E::TargetField>,
    )>,
    mut z_ab: Vec<(E::TargetField, E::TargetField)>,
    mut z_c: Vec<(E::G1Affine, E::G1Affine)>,
    mut challenges: Vec<E::ScalarField>,
    mut challenges_inv: Vec<E::ScalarField>,
) -> Result<(GipaProof<E>, Vec<E::ScalarField>, Vec<E::ScalarField>), Error> {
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

                // See section 3.3 for paper version with equivalent names. Each v and
                // B half is prepared once for every product of the round.
                // Since m_r[i] = r_scale * r^i at every round, both zc_l and zc_r come
                // from ONE paired MSM against r_orig[..split].
                let (cross, zc_pair) = rayon::join(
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
                    || multiexponentiation_pair::<E::G1Affine>(c_left, c_right, &r_orig[..split]),
                );
                let cross = cross?;
                let (raw_l, raw_r) = zc_pair?;
                let mut zc_l_proj = raw_r;
                zc_l_proj.mul_assign(r_scale);
                let mut zc_r_proj = raw_l;
                zc_r_proj.mul_assign(r_scale * r_orig[split]);
                (
                    commitment::Output(cross[0], cross[1]),
                    commitment::Output(cross[2], cross[3]),
                    cross[4],
                    cross[5],
                    commitment::Output(cross[6], cross[7]),
                    commitment::Output(cross[8], cross[9]),
                    zc_l_proj.into_affine(),
                    zc_r_proj.into_affine(),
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
        let c = c_inv
            .inverse()
            .ok_or_else(|| Error::InvalidProof("zero transcript challenge".into()))?;

        // Set up values for next step of recursion concurrently; on BN254,
        // compute each round's GLV decomposition once and share it across vectors.
        let mut next_vkey_res: Option<Result<VKey<E>, Error>> = None;
        let mut next_wkey_res: Option<Result<WKey<E>, Error>> = None;
        if let (Some(c_bn), Some(c_inv_bn)) = (
            crate::bn254::cast_ref::<E::ScalarField, ark_bn254::Fr>(&c),
            crate::bn254::cast_ref::<E::ScalarField, ark_bn254::Fr>(&c_inv),
        ) {
            #[cfg(feature = "gpu")]
            let mut gpu_folded = false;
            #[cfg(feature = "gpu")]
            if split >= ip::gpu_accel::GPU_FOLD_THRESHOLD
                && std::any::TypeId::of::<E>() == std::any::TypeId::of::<ark_bn254::Bn254>()
                && ip::gpu_accel::device_available()
            {
                let (a_l, a_r) = m_a.split_at(split);
                let (b_l, b_r) = m_b.split_at(split);
                let (c_l, c_r) = m_c.split_at(split);

                let g1_l = [
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(a_l).unwrap(),
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(c_l).unwrap(),
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(wk_a_l).unwrap(),
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(wk_b_l).unwrap(),
                ];
                let g1_r = [
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(a_r).unwrap(),
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(c_r).unwrap(),
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(wk_a_r).unwrap(),
                    crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(wk_b_r).unwrap(),
                ];
                let g2_l = [
                    crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(b_l).unwrap(),
                    crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(vk_a_l).unwrap(),
                    crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(vk_b_l).unwrap(),
                ];
                let g2_r = [
                    crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(b_r).unwrap(),
                    crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(vk_a_r).unwrap(),
                    crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(vk_b_r).unwrap(),
                ];

                let (gpu_g1_res, gpu_g2_res) = rayon::join(
                    || ip::gpu_accel::fold_g1_batch(&g1_l, &g1_r, c_bn),
                    || ip::gpu_accel::fold_g2_batch(&g2_l, &g2_r, c_inv_bn),
                );
                let mut g1_vecs = gpu_g1_res?;
                let mut g2_vecs = gpu_g2_res?;
                let next_wk_b =
                    crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(g1_vecs.pop().unwrap())
                        .unwrap();
                let next_wk_a =
                    crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(g1_vecs.pop().unwrap())
                        .unwrap();
                m_c =
                    crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(g1_vecs.pop().unwrap())
                        .unwrap();
                m_a =
                    crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(g1_vecs.pop().unwrap())
                        .unwrap();
                let next_vk_b =
                    crate::bn254::cast_vec::<ark_bn254::G2Affine, E::G2Affine>(g2_vecs.pop().unwrap())
                        .unwrap();
                let next_vk_a =
                    crate::bn254::cast_vec::<ark_bn254::G2Affine, E::G2Affine>(g2_vecs.pop().unwrap())
                        .unwrap();
                m_b =
                    crate::bn254::cast_vec::<ark_bn254::G2Affine, E::G2Affine>(g2_vecs.pop().unwrap())
                        .unwrap();
                next_vkey_res = Some(Ok(VKey::<E> {
                    a: next_vk_a,
                    b: next_vk_b,
                }));
                next_wkey_res = Some(Ok(WKey::<E> {
                    a: next_wk_a,
                    b: next_wk_b,
                }));
                gpu_folded = true;
            }
            #[cfg(feature = "gpu")]
            let run_cpu = !gpu_folded;
            #[cfg(not(feature = "gpu"))]
            let run_cpu = true;
            if run_cpu {
                let g1_decomp = crate::bn254::glv::G1GlvDecomp::from_scalar(c_bn);
                let g2_decomp = crate::bn254::glv::G2GlvDecomp::from_scalar(c_inv_bn);
                let fold_g1 = |left: &[E::G1Affine], right: &[E::G1Affine]| -> Vec<E::G1Affine> {
                    let l =
                        crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(left).unwrap();
                    let r = crate::bn254::cast_slice::<E::G1Affine, ark_bn254::G1Affine>(right)
                        .unwrap();
                    let out = crate::bn254::glv::fold_g1_with_decomp(l, r, &g1_decomp);
                    crate::bn254::cast_vec::<ark_bn254::G1Affine, E::G1Affine>(out).unwrap()
                };
                let fold_g2 = |left: &[E::G2Affine], right: &[E::G2Affine]| -> Vec<E::G2Affine> {
                    let l =
                        crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(left).unwrap();
                    let r = crate::bn254::cast_slice::<E::G2Affine, ark_bn254::G2Affine>(right)
                        .unwrap();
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

                rayon::scope(|s| {
                    s.spawn(|_| next_a = fold_g1(a_l, a_r));
                    s.spawn(|_| next_b = fold_g2(b_l, b_r));
                    s.spawn(|_| next_c = fold_g1(c_l, c_r));
                    s.spawn(|_| next_vk_a = fold_g2(vk_a_l, vk_a_r));
                    s.spawn(|_| next_vk_b = fold_g2(vk_b_l, vk_b_r));
                    s.spawn(|_| next_wk_a = fold_g1(wk_a_l, wk_a_r));
                    s.spawn(|_| next_wk_b = fold_g1(wk_b_l, wk_b_r));
                });

                m_a = next_a;
                m_b = next_b;
                m_c = next_c;
                next_vkey_res = Some(Ok(VKey::<E> {
                    a: next_vk_a,
                    b: next_vk_b,
                }));
                next_wkey_res = Some(Ok(WKey::<E> {
                    a: next_wk_a,
                    b: next_wk_b,
                }));
            }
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
            rayon::scope(|s| {
                s.spawn(|_| compress(&mut m_a, split, &c));
                s.spawn(|_| compress(&mut m_b, split, &c_inv));
                s.spawn(|_| compress(&mut m_c, split, &c));
                s.spawn(|_| next_vkey_res = Some(vk_left.compress(&vk_right, &c_inv)));
                s.spawn(|_| next_wkey_res = Some(wk_left.compress(&wk_right, &c)));
            });
        }
        r_scale *= E::ScalarField::one() + c_inv * r_orig[split];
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
    assert!(m_c.len() == 1);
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
    let vkey_poly = polynomial_coefficients_from_transcript(transcript, &G::ScalarField::one());

    // f_v(z)
    let vkey_poly_z = polynomial_evaluation_product_form_from_transcript(
        transcript,
        kzg_challenge,
        &G::ScalarField::one(),
    );
    create_kzg_opening(
        srs_powers_alpha_table,
        srs_powers_beta_table,
        &vkey_poly,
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
        &fw,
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

/// Divides `coeffs` (with `coeffs[0]` shifted by `-eval_poly`) by `(X - z)` using synthetic
/// division. Uses a 2-pass parallel block Horner scan when `coeffs.len() >= 4096`.
/// Returns `(quotient_coeffs_padded_to_len, remainder)`.
fn divide_by_linear<F: Field>(coeffs: &[F], eval_poly: F, z: F) -> (Vec<F>, F) {
    let m = coeffs.len();
    debug_assert!(m >= 1);
    if m == 1 {
        return (vec![F::zero()], coeffs[0] - eval_poly);
    }

    if m < 4096 {
        let mut q = vec![F::zero(); m];
        let mut acc = coeffs[m - 1];
        q[m - 2] = acc;
        for i in (1..m - 1).rev() {
            acc = coeffs[i] + z * acc;
            q[i - 1] = acc;
        }
        let rem = (coeffs[0] - eval_poly) + z * acc;
        return (q, rem);
    }

    // Parallel 2-pass block Horner scan over `B` blocks covering `coeffs[0..m]`.
    // In `buf[0..m]`, we compute `buf[j] = coeffs[j] + z * buf[j + 1]` (with `coeffs[0] - eval_poly`
    // at index 0), so `buf[0]` is the remainder and `buf[1..m]` are the quotient coefficients.
    let threads = rayon::current_num_threads().max(1);
    let num_blocks = (threads * 2).min(m / 256).max(2);
    let mut buf = vec![F::zero(); m];
    let block_bounds: Vec<(usize, usize)> = (0..num_blocks)
        .map(|b| (b * m / num_blocks, (b + 1) * m / num_blocks))
        .collect();

    // Pass 1: independent local Horner per block -> `(local_bottom, z^block_len)`.
    let mut slices: Vec<&mut [F]> = Vec::with_capacity(num_blocks);
    let mut rest = buf.as_mut_slice();
    for &(lo, hi) in &block_bounds {
        let (head, tail) = rest.split_at_mut(hi - lo);
        slices.push(head);
        rest = tail;
    }

    let summaries: Vec<(F, F)> = slices
        .par_iter_mut()
        .zip(block_bounds.par_iter())
        .map(|(out, &(lo, hi))| {
            let len = hi - lo;
            let mut acc = coeffs[hi - 1];
            out[len - 1] = acc;
            for k in (0..len - 1).rev() {
                let c = if lo + k == 0 {
                    coeffs[0] - eval_poly
                } else {
                    coeffs[lo + k]
                };
                acc = c + z * acc;
                out[k] = acc;
            }
            (acc, z.pow([len as u64]))
        })
        .collect();

    // Serial prefix scan over the `num_blocks` summaries from top block down to block 0.
    let mut carry_in = vec![F::zero(); num_blocks];
    for b in (0..num_blocks - 1).rev() {
        let (s_hi, p_hi) = summaries[b + 1];
        carry_in[b] = s_hi + p_hi * carry_in[b + 1];
    }

    // Pass 2: propagate `carry_in[b]` downward through each block in parallel.
    slices
        .into_par_iter()
        .zip(carry_in.into_par_iter())
        .for_each(|(out, mut c)| {
            if c.is_zero() {
                return;
            }
            for slot in out.iter_mut().rev() {
                c *= z;
                *slot += c;
            }
        });

    let rem = buf[0];
    // Shift `buf[1..m]` left by 1 into `quotient[0..m-1]` with trailing zero.
    buf.copy_within(1..m, 0);
    buf[m - 1] = F::zero();
    (buf, rem)
}

/// Returns the KZG opening proof for the given commitment key. Specifically, it
/// returns $g^{f(alpha) - f(z) / (alpha - z)}$ for $a$ and $b$, and rejects a
/// claimed f(z) that is not the polynomial's value.
fn create_kzg_opening<G: AffineRepr>(
    srs_powers_alpha_table: &[G], // h^alpha^i
    srs_powers_beta_table: &[G],  // h^beta^i
    poly_coeffs: &[G::ScalarField],
    eval_poly: G::ScalarField,
    kzg_challenge: &G::ScalarField,
) -> Result<KZGOpening<G>, Error> {
    if poly_coeffs.len() != srs_powers_alpha_table.len()
        || poly_coeffs.len() != srs_powers_beta_table.len()
    {
        return Err(Error::InvalidSRS(format!(
            "SRS lens ({}, {}) != coefficients len {}",
            srs_powers_alpha_table.len(),
            srs_powers_beta_table.len(),
            poly_coeffs.len(),
        )));
    }

    // f(X) - f(z) = (X - z) q(X) + rem; rem = 0 exactly when eval_poly = f(z)
    let (quotient_polynomial_coeffs, remainder) =
        divide_by_linear(poly_coeffs, eval_poly, *kzg_challenge);
    if !remainder.is_zero() {
        return Err(Error::InvalidProof(
            "KZG evaluation leaves a nonzero remainder".to_string(),
        ));
    }

    let (a, b) = multiexponentiation_pair(
        srs_powers_alpha_table,
        srs_powers_beta_table,
        &quotient_polynomial_coeffs,
    )?;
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
    let total = 1usize << transcript.len();
    let mut coefficients = vec![F::zero(); total];
    coefficients[0] = F::one();
    let mut power_2_r = *r_shift;

    for (i, x) in transcript.iter().enumerate() {
        let n = 1usize << i;
        if i > 0 {
            power_2_r = power_2_r.square();
        }
        let factor = *x * power_2_r;
        let (lo, hi) = coefficients[..2 * n].split_at_mut(n);
        if n >= 512 {
            hi.par_iter_mut()
                .zip(lo.par_iter())
                .for_each(|(dst, src)| *dst = *src * factor);
        } else {
            for (dst, src) in hi.iter_mut().zip(lo.iter()) {
                *dst = *src * factor;
            }
        }
    }

    coefficients
}

#[cfg(test)]
mod independent_quotient_regression {
    use super::*;
    use ark_bn254::{Bn254, Fr, G1Affine};
    use ark_ec::VariableBaseMSM;
    use ark_ff::{One, PrimeField, Zero};

    #[test]
    fn w_opening_uses_the_shifted_polynomial_and_its_value() {
        use rand_core::SeedableRng;
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0x57_0934);
        let srs = crate::srs::setup_fake_srs::<Bn254, _>(&mut rng, 4);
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
            &full,
            shifted_twice,
            &generic,
        )
        .is_err());
    }

    #[test]
    fn kzg_opening_requires_the_claimed_evaluation() {
        use rand_core::SeedableRng;
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0x4B_5A47);
        let srs = crate::srs::setup_fake_srs::<Bn254, _>(&mut rng, 4);
        let coefficients = [5u64, 0, 3, 8].map(Fr::from).to_vec();
        let eval = |z: Fr| coefficients.iter().rev().fold(Fr::zero(), |s, c| s * z + c);
        let open = |value: Fr, z: Fr| {
            create_kzg_opening::<G1Affine>(
                &srs.g_alpha_powers[..4],
                &srs.g_beta_powers[..4],
                &coefficients,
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

    #[test]
    fn parallel_linear_division_and_powers_match_sequential() {
        use ark_std::UniformRand;
        use rand_core::SeedableRng;

        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0xD17_4096);
        let s = Fr::rand(&mut rng);
        let powers = crate::structured_scalar_power(4096, &s);
        let mut expected_p = Fr::one();
        for (i, &p) in powers.iter().enumerate() {
            assert_eq!(p, expected_p, "power mismatch at {i}");
            expected_p *= s;
        }

        let transcript: Vec<Fr> = (0..12).map(|_| Fr::rand(&mut rng)).collect();
        let shift = Fr::rand(&mut rng);
        let z = Fr::rand(&mut rng);
        let coeffs = polynomial_coefficients_from_transcript(&transcript, &shift);
        let eval_z = polynomial_evaluation_product_form_from_transcript(&transcript, &z, &shift);
        let (q, rem) = divide_by_linear(&coeffs, eval_z, z);
        assert!(rem.is_zero());
        assert_eq!(q.len(), coeffs.len());
        assert!(q[coeffs.len() - 1].is_zero());
        // Verify (X - z) * q(X) + eval_z == f(X) at a random point t.
        let t = Fr::rand(&mut rng);
        let eval_poly = |c: &[Fr], x: Fr| c.iter().rev().fold(Fr::zero(), |a, b| a * x + b);
        assert_eq!((t - z) * eval_poly(&q, t) + eval_z, eval_poly(&coeffs, t));
        // Wrong evaluation produces exact nonzero remainder.
        let (_, bad_rem) = divide_by_linear(&coeffs, eval_z + Fr::from(7u64), z);
        assert_eq!(bad_rem, -Fr::from(7u64));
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
