//! Ark 0.4 boundary. Every crossing uses canonical coordinates.
use super::wire::{self, Aggregate, G1, G2, Gt, Result, Round, Scalar};
use ark04_bn254::{Bn254, Fq, Fq2, Fq6, Fq12, Fr, G1Affine, G2Affine};
use ark04_ec::AffineRepr;
use ark04_ff::PrimeField;
use rayon::prelude::*;
use snarkpack_native::{
    AggregateProof, CommitmentOutput as Pair, GipaProof, KZGOpening, TippMippProof,
};

fn fq(w: &[u64]) -> Fq {
    Fq::from_bigint(ark04_ff::BigInt(w.try_into().unwrap())).expect("checked canonical Fq")
}
fn fq2(w: &[u64]) -> Fq2 {
    Fq2::new(fq(&w[..4]), fq(&w[4..8]))
}
pub fn scalar(s: Scalar) -> Fr {
    Fr::from_bigint(ark04_ff::BigInt(s.words())).expect("checked canonical Fr")
}
pub fn g1(p: G1) -> G1Affine {
    let w = p.words();
    if w[0] == 1 {
        G1Affine::zero()
    } else {
        G1Affine::new_unchecked(fq(&w[1..5]), fq(&w[5..9]))
    }
}
pub fn g2(p: G2) -> G2Affine {
    let w = p.words();
    if w[0] == 1 {
        G2Affine::zero()
    } else {
        G2Affine::new_unchecked(fq2(&w[1..9]), fq2(&w[9..17]))
    }
}
pub fn gt(t: Gt) -> Fq12 {
    let w = t.words();
    let f = |i| fq2(&w[i..i + 8]);
    Fq12::new(Fq6::new(f(0), f(8), f(16)), Fq6::new(f(24), f(32), f(40)))
}
pub fn from_g1(p: G1Affine) -> Result<G1> {
    let mut w = [0; 9];
    if p.is_zero() {
        w[0] = 1;
    } else {
        w[1..5].copy_from_slice(&p.x.into_bigint().0);
        w[5..9].copy_from_slice(&p.y.into_bigint().0);
    }
    G1::new(w)
}
pub fn from_g2(p: G2Affine) -> Result<G2> {
    let mut w = [0; 17];
    if p.is_zero() {
        w[0] = 1;
    } else {
        for (dst, v) in w[1..]
            .chunks_exact_mut(4)
            .zip([p.x.c0, p.x.c1, p.y.c0, p.y.c1])
        {
            dst.copy_from_slice(&v.into_bigint().0);
        }
    }
    G2::new(w)
}
pub fn from_gt(p: Fq12) -> Result<Gt> {
    let mut w = [0; 48];
    for (dst, v) in w.chunks_exact_mut(4).zip([
        p.c0.c0.c0, p.c0.c0.c1, p.c0.c1.c0, p.c0.c1.c1, p.c0.c2.c0, p.c0.c2.c1, p.c1.c0.c0,
        p.c1.c0.c1, p.c1.c1.c0, p.c1.c1.c1, p.c1.c2.c0, p.c1.c2.c1,
    ]) {
        dst.copy_from_slice(&v.into_bigint().0);
    }
    Gt::new(w)
}
/// Internal converter for prover-generated `Fq12` outputs from `final_exponentiation`
/// (already canonical limbs in the prime-order `GT` subgroup).
pub(crate) fn from_gt_prover_unchecked(p: Fq12) -> Gt {
    let mut w = [0; 48];
    for (dst, v) in w.chunks_exact_mut(4).zip([
        p.c0.c0.c0, p.c0.c0.c1, p.c0.c1.c0, p.c0.c1.c1, p.c0.c2.c0, p.c0.c2.c1, p.c1.c0.c0,
        p.c1.c0.c1, p.c1.c1.c0, p.c1.c1.c1, p.c1.c2.c0, p.c1.c2.c1,
    ]) {
        dst.copy_from_slice(&v.into_bigint().0);
    }
    Gt::new_unchecked_prover(w)
}
pub fn export(p: &AggregateProof<Bn254>, expected_n: usize) -> Result<Aggregate> {
    export_impl(p, expected_n, false)
}
pub(crate) fn export_from_prover(
    p: &AggregateProof<Bn254>,
    expected_n: usize,
) -> Result<Aggregate> {
    export_impl(p, expected_n, true)
}
fn export_impl(
    p: &AggregateProof<Bn254>,
    expected_n: usize,
    trust_prover_gt: bool,
) -> Result<Aggregate> {
    let k = wire::batch(expected_n)?;
    p.parsing_check().map_err(|_| "invalid Native aggregate")?;
    let g = &p.tmipp.gipa;
    if g.nproofs as usize != expected_n {
        return Err("Native count mismatch");
    }
    let convert_gt = |v: Fq12| -> Result<Gt> {
        if trust_prover_gt {
            Ok(from_gt_prover_unchecked(v))
        } else {
            from_gt(v)
        }
    };
    let (rounds_res, top_gt_res) = rayon::join(
        || {
            (0..k)
                .into_par_iter()
                .map(|i| {
                    let gts = [
                        g.z_ab[i].0,
                        g.z_ab[i].1,
                        g.comms_ab[i].0.0,
                        g.comms_ab[i].0.1,
                        g.comms_ab[i].1.0,
                        g.comms_ab[i].1.1,
                        g.comms_c[i].0.0,
                        g.comms_c[i].0.1,
                        g.comms_c[i].1.0,
                        g.comms_c[i].1.1,
                    ];
                    let checked_gt: Vec<Result<Gt>> = if trust_prover_gt {
                        gts.iter().map(|&v| Ok(from_gt_prover_unchecked(v))).collect()
                    } else {
                        gts.par_iter().map(|&v| from_gt(v)).collect()
                    };
                    let zl = checked_gt[0]?;
                    let zr = checked_gt[1]?;
                    let ql = from_g1(g.z_c[i].0)?;
                    let qr = from_g1(g.z_c[i].1)?;
                    Ok(Round {
                        zl,
                        zr,
                        ql,
                        qr,
                        d1l: checked_gt[2]?,
                        d2l: checked_gt[3]?,
                        d1r: checked_gt[4]?,
                        d2r: checked_gt[5]?,
                        t1l: checked_gt[6]?,
                        t2l: checked_gt[7]?,
                        t1r: checked_gt[8]?,
                        t2r: checked_gt[9]?,
                    })
                })
                .collect::<Vec<Result<Round>>>()
        },
        || {
            [p.com_ab.0, p.com_ab.1, p.com_c.0, p.com_c.1, p.ip_ab]
                .par_iter()
                .map(|&v| convert_gt(v))
                .collect::<Vec<Result<Gt>>>()
        },
    );
    let rounds = rounds_res.into_iter().collect::<Result<Vec<_>>>()?;
    let top_gt = top_gt_res.into_iter().collect::<Result<Vec<_>>>()?;
    Ok(Aggregate {
        n: expected_n,
        d1: top_gt[0],
        d2: top_gt[1],
        t1: top_gt[2],
        t2: top_gt[3],
        z: top_gt[4],
        q: from_g1(p.agg_c)?,
        rounds,
        a: from_g1(g.final_a)?,
        b: from_g2(g.final_b)?,
        c: from_g1(g.final_c)?,
        v1: from_g2(g.final_vkey.0)?,
        v2: from_g2(g.final_vkey.1)?,
        w1: from_g1(g.final_wkey.0)?,
        w2: from_g1(g.final_wkey.1)?,
        pi_v1: from_g2(p.tmipp.vkey_opening.0)?,
        pi_v2: from_g2(p.tmipp.vkey_opening.1)?,
        pi_w1: from_g1(p.tmipp.wkey_opening.0)?,
        pi_w2: from_g1(p.tmipp.wkey_opening.1)?,
    })
}
pub fn import(p: &Aggregate, expected_n: usize) -> Result<AggregateProof<Bn254>> {
    if p.n != expected_n || p.rounds.len() != wire::batch(expected_n)? {
        return Err("aggregate shape");
    }
    let g = GipaProof {
        nproofs: expected_n as u32,
        comms_ab: p
            .rounds
            .iter()
            .map(|r| (Pair(gt(r.d1l), gt(r.d2l)), Pair(gt(r.d1r), gt(r.d2r))))
            .collect(),
        comms_c: p
            .rounds
            .iter()
            .map(|r| (Pair(gt(r.t1l), gt(r.t2l)), Pair(gt(r.t1r), gt(r.t2r))))
            .collect(),
        z_ab: p.rounds.iter().map(|r| (gt(r.zl), gt(r.zr))).collect(),
        z_c: p.rounds.iter().map(|r| (g1(r.ql), g1(r.qr))).collect(),
        final_a: g1(p.a),
        final_b: g2(p.b),
        final_c: g1(p.c),
        final_vkey: (g2(p.v1), g2(p.v2)),
        final_wkey: (g1(p.w1), g1(p.w2)),
    };
    let out = AggregateProof {
        com_ab: Pair(gt(p.d1), gt(p.d2)),
        com_c: Pair(gt(p.t1), gt(p.t2)),
        ip_ab: gt(p.z),
        agg_c: g1(p.q),
        tmipp: TippMippProof {
            gipa: g,
            vkey_opening: KZGOpening(g2(p.pi_v1), g2(p.pi_v2)),
            wkey_opening: KZGOpening(g1(p.pi_w1), g1(p.pi_w2)),
        },
    };
    out.parsing_check()
        .map_err(|_| "invalid Native aggregate")?;
    Ok(out)
}

pub(crate) fn vk(
    v: &crate::groth16::VerificationKey,
) -> Result<ark04_groth16::VerifyingKey<Bn254>> {
    if v.k.is_empty() {
        return Err("empty verification key");
    }
    Ok(ark04_groth16::VerifyingKey {
        alpha_g1: g1(G1::from_value(v.alpha)?),
        beta_g2: g2(G2::from_value(v.beta)?),
        gamma_g2: g2(G2::from_value(v.gamma)?),
        delta_g2: g2(G2::from_value(v.delta)?),
        gamma_abc_g1: v
            .k
            .iter()
            .map(|&p| G1::from_value(p).map(g1))
            .collect::<Result<Vec<_>>>()?,
    })
}

#[cfg(feature = "gpu")]
mod gpu_validate {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Bn254Fp {
        limbs: [u64; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Bn254Fp2 {
        c0: Bn254Fp,
        c1: Bn254Fp,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Bn254G1Affine {
        x: Bn254Fp,
        y: Bn254Fp,
        infinity: u32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Bn254G2Affine {
        x: Bn254Fp2,
        y: Bn254Fp2,
        infinity: u32,
        _pad0: u32,
    }

    unsafe extern "C" {
        fn bn254_cuda_validate_groth16_proofs(
            a: *const Bn254G1Affine,
            b: *const Bn254G2Affine,
            c: *const Bn254G1Affine,
            len: u64,
            first_bad_idx: *mut u64,
        ) -> i32;
    }

    #[inline(always)]
    fn fq05_to_04(v: ark_bn254::Fq) -> Fq {
        ark04_ff::Fp(ark04_ff::BigInt((v.0).0), std::marker::PhantomData)
    }

    #[inline(always)]
    fn g1_to_ffi(p: &ark_bn254::G1Affine) -> Bn254G1Affine {
        if p.infinity {
            Bn254G1Affine {
                x: Bn254Fp { limbs: [0; 4] },
                y: Bn254Fp { limbs: [0; 4] },
                infinity: 1,
                _pad0: 0,
            }
        } else {
            Bn254G1Affine {
                x: Bn254Fp { limbs: (p.x.0).0 },
                y: Bn254Fp { limbs: (p.y.0).0 },
                infinity: 0,
                _pad0: 0,
            }
        }
    }

    #[inline(always)]
    fn g2_to_ffi(p: &ark_bn254::G2Affine) -> Bn254G2Affine {
        if p.infinity {
            Bn254G2Affine {
                x: Bn254Fp2::default(),
                y: Bn254Fp2::default(),
                infinity: 1,
                _pad0: 0,
            }
        } else {
            Bn254G2Affine {
                x: Bn254Fp2 {
                    c0: Bn254Fp { limbs: (p.x.c0.0).0 },
                    c1: Bn254Fp { limbs: (p.x.c1.0).0 },
                },
                y: Bn254Fp2 {
                    c0: Bn254Fp { limbs: (p.y.c0.0).0 },
                    c1: Bn254Fp { limbs: (p.y.c1.0).0 },
                },
                infinity: 0,
                _pad0: 0,
            }
        }
    }

    pub(super) fn convert_unchecked_split(
        proofs: &[crate::groth16::Proof],
    ) -> (Vec<G1Affine>, Vec<G2Affine>, Vec<G1Affine>) {
        debug_assert_eq!((ark_bn254::Fq::from(7u64).0).0, (Fq::from(7u64).0).0);
        let to_g1 = |p: &ark_bn254::G1Affine| {
            if p.infinity {
                G1Affine::zero()
            } else {
                G1Affine::new_unchecked(fq05_to_04(p.x), fq05_to_04(p.y))
            }
        };
        let to_g2 = |p: &ark_bn254::G2Affine| {
            if p.infinity {
                G2Affine::zero()
            } else {
                G2Affine::new_unchecked(
                    Fq2::new(fq05_to_04(p.x.c0), fq05_to_04(p.x.c1)),
                    Fq2::new(fq05_to_04(p.y.c0), fq05_to_04(p.y.c1)),
                )
            }
        };
        let (a, (b, c)) = rayon::join(
            || proofs.par_iter().map(|p| to_g1(&p.a)).collect(),
            || {
                rayon::join(
                    || proofs.par_iter().map(|p| to_g2(&p.b)).collect(),
                    || proofs.par_iter().map(|p| to_g1(&p.c)).collect(),
                )
            },
        );
        (a, b, c)
    }

    pub(super) fn report_bad_proof(bad: &crate::groth16::Proof) -> wire::Error {
        if let Err(e) = G1::from_value(bad.a) {
            return e;
        }
        if let Err(e) = G2::from_value(bad.b) {
            return e;
        }
        if let Err(e) = G1::from_value(bad.c) {
            return e;
        }
        "invalid proof"
    }

    pub(super) fn convert_validated(
        proofs: &[crate::groth16::Proof],
    ) -> Option<Result<Vec<ark04_groth16::Proof<Bn254>>>> {
        if proofs.is_empty() || flock_cuda_ffi::gpu::device_count() == 0 {
            return None;
        }
        debug_assert_eq!((ark_bn254::Fq::from(7u64).0).0, (Fq::from(7u64).0).0);
        let (a_ffi, (b_ffi, c_ffi)): (Vec<_>, (Vec<_>, Vec<_>)) = rayon::join(
            || proofs.par_iter().map(|p| g1_to_ffi(&p.a)).collect(),
            || {
                rayon::join(
                    || proofs.par_iter().map(|p| g2_to_ffi(&p.b)).collect(),
                    || proofs.par_iter().map(|p| g1_to_ffi(&p.c)).collect(),
                )
            },
        );
        let mut first_bad: u64 = proofs.len() as u64;
        let rc = unsafe {
            bn254_cuda_validate_groth16_proofs(
                a_ffi.as_ptr(),
                b_ffi.as_ptr(),
                c_ffi.as_ptr(),
                proofs.len() as u64,
                &mut first_bad,
            )
        };
        if rc != 0 {
            return None;
        }
        if (first_bad as usize) < proofs.len() {
            let bad = &proofs[first_bad as usize];
            if let Err(e) = G1::from_value(bad.a) {
                return Some(Err(e));
            }
            if let Err(e) = G2::from_value(bad.b) {
                return Some(Err(e));
            }
            if let Err(e) = G1::from_value(bad.c) {
                return Some(Err(e));
            }
            return Some(Err("invalid proof"));
        }
        let converted = proofs
            .par_iter()
            .map(|p| ark04_groth16::Proof {
                a: if p.a.infinity {
                    G1Affine::zero()
                } else {
                    G1Affine::new_unchecked(fq05_to_04(p.a.x), fq05_to_04(p.a.y))
                },
                b: if p.b.infinity {
                    G2Affine::zero()
                } else {
                    G2Affine::new_unchecked(
                        Fq2::new(fq05_to_04(p.b.x.c0), fq05_to_04(p.b.x.c1)),
                        Fq2::new(fq05_to_04(p.b.y.c0), fq05_to_04(p.b.y.c1)),
                    )
                },
                c: if p.c.infinity {
                    G1Affine::zero()
                } else {
                    G1Affine::new_unchecked(fq05_to_04(p.c.x), fq05_to_04(p.c.y))
                },
            })
            .collect();
        Some(Ok(converted))
    }
}

/// Aggregate original ordinary Flock proofs with the reused Native prover.
pub fn aggregate(
    trust: &super::trust::TrustedBundle,
    publics: &[u64],
    proofs: &[crate::groth16::Proof],
) -> Result<Aggregate> {
    if proofs.len() != trust.n() {
        return Err("original proof count");
    }
    let mut t = super::transcript::NativeTranscript::new_for_prover(trust, publics)?;
    #[cfg(feature = "gpu")]
    if proofs.len() >= 128 && flock_cuda_ffi::gpu::device_count() > 0 {
        let (a, b, c) = gpu_validate::convert_unchecked_split(proofs);
        let agg = snarkpack_native::aggregate_proofs_bn254_validated(
            &trust.prover,
            &mut t,
            &a,
            &b,
            &c,
        )
        .map_err(|_| "Native aggregation failed")?;
        return match agg {
            snarkpack_native::ValidatedAggResult::Ok(p) => export_from_prover(&p, trust.n()),
            snarkpack_native::ValidatedAggResult::InvalidProof(idx) => {
                Err(gpu_validate::report_bad_proof(&proofs[idx]))
            }
        };
    }
    // Points are checked independently in parallel; the first failure in proof
    // order is reported.
    #[cfg(feature = "gpu")]
    let proofs = match gpu_validate::convert_validated(proofs) {
        Some(res) => res?,
        None => proofs
            .par_iter()
            .map(|p| {
                Ok(ark04_groth16::Proof {
                    a: g1(G1::from_value(p.a)?),
                    b: g2(G2::from_value(p.b)?),
                    c: g1(G1::from_value(p.c)?),
                })
            })
            .collect::<Vec<Result<_>>>()
            .into_iter()
            .collect::<Result<Vec<_>>>()?,
    };
    #[cfg(not(feature = "gpu"))]
    let proofs = proofs
        .par_iter()
        .map(|p| {
            Ok(ark04_groth16::Proof {
                a: g1(G1::from_value(p.a)?),
                b: g2(G2::from_value(p.b)?),
                c: g1(G1::from_value(p.c)?),
            })
        })
        .collect::<Vec<Result<_>>>()
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let p = snarkpack_native::aggregate_proofs(&trust.prover, &mut t, &proofs)
        .map_err(|_| "Native aggregation failed")?;
    export_from_prover(&p, trust.n())
}
/// Independent randomized Native oracle; this result is never circuit advice.
pub fn verify(
    trust: &super::trust::TrustedBundle,
    publics: &[u64],
    proof: &Aggregate,
) -> Result<()> {
    let flat = trust.publics(publics)?;
    let l = trust.l();
    let inputs = if l == 0 {
        vec![Vec::new(); trust.n()]
    } else {
        flat.chunks_exact(l)
            .map(|row| row.iter().copied().map(scalar).collect())
            .collect()
    };
    let p = import(proof, trust.n())?;
    let mut t = super::transcript::NativeTranscript::new(trust, publics)?;
    snarkpack_native::verify_aggregate_proof(
        &trust.verifier,
        &ark04_groth16::prepare_verifying_key(&trust.vk),
        &inputs,
        &p,
        rand08::rngs::OsRng,
        &mut t,
    )
    .map_err(|_| "Native verification failed")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{groth16, snarkpack::trust};
    use ark_ec::CurveGroup;
    use ark_ff::Field;
    use rand08::SeedableRng;

    fn fixture() -> (groth16::VerificationKey, groth16::Proof) {
        let j: serde_json::Value =
            serde_json::from_str(include_str!("../../testdata/ordinary-1.json")).unwrap();
        let f = |v: &serde_json::Value| v.as_str().unwrap().parse::<ark_bn254::Fq>().unwrap();
        let g = |v: &serde_json::Value| ark_bn254::G1Affine::new_unchecked(f(&v[0]), f(&v[1]));
        let h = |v: &serde_json::Value| {
            ark_bn254::G2Affine::new_unchecked(
                ark_bn254::Fq2::new(f(&v[0]), f(&v[1])),
                ark_bn254::Fq2::new(f(&v[2]), f(&v[3])),
            )
        };
        let key = groth16::VerificationKey {
            alpha: g(&j["alpha"]),
            beta: h(&j["beta"]),
            gamma: h(&j["gamma"]),
            delta: h(&j["delta"]),
            k: vec![g(&j["K"][0]), g(&j["K"][1])],
        };
        let proof = groth16::Proof {
            a: g(&j["A"]),
            b: h(&j["B"]),
            c: g(&j["C"]),
        };
        (key, proof)
    }

    #[test]
    fn checked_conversion_reports_the_first_invalid_proof_in_order() {
        let (key, original) = fixture();
        let srs = snarkpack_native::srs::setup_fake_srs::<Bn254, _>(
            &mut rand08::rngs::StdRng::seed_from_u64(0x535253),
            16,
        );
        let pin = trust::srs_digest(&srs, 16).unwrap();
        let n = 8;
        let bundle = trust::TrustedBundle::new(&key, &srs, 16, n, pin).unwrap();
        let publics = (0..n).flat_map(|_| [9, 0, 0, 0]).collect::<Vec<u64>>();
        let proofs = (1..=n)
            .map(|i| {
                let s = ark_bn254::Fr::from(i as u64);
                groth16::Proof {
                    a: (original.a * s).into_affine(),
                    b: (original.b * s.inverse().unwrap()).into_affine(),
                    c: original.c,
                }
            })
            .collect::<Vec<_>>();
        let good = aggregate(&bundle, &publics, &proofs).unwrap();
        verify(&bundle, &publics, &good).unwrap();
        let off_curve = ark_bn254::G1Affine::new_unchecked(1u64.into(), 1u64.into());
        let torsion = (0..100u64)
            .find_map(|i| {
                ark_bn254::G2Affine::get_point_from_x_unchecked(
                    ark_bn254::Fq2::new(i.into(), 1u64.into()),
                    false,
                )
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
            })
            .unwrap();
        for (g2_index, g1_index, expected) in [(1, 6, "invalid G2"), (6, 1, "invalid G1")] {
            let mut bad = proofs.clone();
            bad[g2_index].b = torsion;
            bad[g1_index].c = off_curve;
            assert_eq!(aggregate(&bundle, &publics, &bad).err(), Some(expected));
        }
    }
}
