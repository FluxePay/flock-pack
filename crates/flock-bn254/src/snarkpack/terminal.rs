//! Ten exact coefficient equalities; no randomized product of residuals.
use super::{
    circuit::{AggregateWires, Endpoints},
    native,
    trust::TrustedBundle,
    wire,
};
use crate::{
    extension::{Context, Element, Fp, Fp2, Fp12},
    group::Point,
    pairing::{Prepared, final_exponentiation, miller_loop},
    trace::BigUint,
};
use ark_bn254::{G1Affine, G2Affine};
use ark04_ec::CurveGroup;

pub(super) fn emit(
    c: &Context<'_>,
    trust: &TrustedBundle,
    p: &AggregateWires,
    z: &BigUint,
    e: &mut Endpoints,
) -> wire::Result<()> {
    let vk = &trust.vk;
    let srs = &trust.verifier;
    let alpha = native::from_g1(vk.alpha_g1)?.value();
    let ic_bases = vk
        .gamma_abc_g1
        .iter()
        .map(|&p| native::from_g1(p).map(|g| g.value()))
        .collect::<wire::Result<Vec<_>>>()?;
    let beta = Prepared::constant(c, native::from_g2(vk.beta_g2)?.value());
    let gamma = Prepared::constant(c, native::from_g2(vk.gamma_g2)?.value());
    let delta = Prepared::constant(c, native::from_g2(vk.delta_g2)?.value());
    let g = native::from_g1(srs.g.into_affine())?.value();
    let h = native::from_g2(srs.h.into_affine())?.value();
    let gs = [srs.g_alpha, srs.g_beta].map(|v| native::from_g1(v.into_affine()).map(|p| p.value()));
    let hs = [srs.h_alpha, srs.h_beta].map(|v| native::from_g2(v.into_affine()).map(|p| p.value()));
    let scaled_alpha = Point::fixed_msm(c, &e.sum, G1Affine::identity(), alpha);
    assert_eq!(ic_bases.len(), e.weighted_publics.len() + 1);
    let mut ic_scalars = Vec::with_capacity(ic_bases.len());
    ic_scalars.push(e.sum.clone());
    ic_scalars.extend(e.weighted_publics.iter().cloned());
    let inputs = Point::fixed_multi_msm(c, &ic_bases, &ic_scalars);
    let folded = &e.folds.last().unwrap().gt;
    let mut lhs = Vec::with_capacity(10);
    let mut rhs = Vec::with_capacity(10);
    let mut pairs_count = 0;
    let mut equation = |pairs: &[(&Point<Fp>, &Prepared)], target: &Fp12| {
        let value = final_exponentiation(c, &miller_loop(c, pairs));
        value.assert_equal(c, target);
        lhs.push(value);
        rhs.push(target.clone());
        pairs_count += pairs.len();
    };
    equation(
        &[(&scaled_alpha, &beta), (&inputs, &gamma), (&p.q, &delta)],
        p.z.value(),
    );
    let neg_g = Point::<Fp>::from_native(c, -g);
    let zg = Point::fixed_msm(c, z, G1Affine::identity(), g);
    let fvh = Point::fixed_msm_g2(c, &e.fv_z, G2Affine::identity(), h);
    let fwg = Point::fixed_msm(c, &e.fw_z, G1Affine::identity(), g);
    let zh = Point::fixed_msm_g2(c, z, G2Affine::identity(), h);
    let one = Fp12::one(c);
    for ((v, pi), ga) in [(&p.v1, &p.pi_v1), (&p.v2, &p.pi_v2)].into_iter().zip(gs) {
        let key = Prepared::variable(c, &v.add(c, &fvh.neg(c)));
        let sigma = Point::<Fp>::from_native(c, ga?).add(c, &zg.neg(c));
        equation(
            &[(&neg_g, &key), (&sigma, &Prepared::variable(c, pi))],
            &one,
        );
    }
    let neg_h = Prepared::constant(c, -h);
    for ((w, pi), ha) in [(&p.w1, &p.pi_w1), (&p.w2, &p.pi_w2)].into_iter().zip(hs) {
        let key = w.add(c, &fwg.neg(c));
        let sigma = Point::<Fp2>::from_native(c, ha?).add(c, &zh.neg(c));
        equation(
            &[(&key, &neg_h), (pi, &Prepared::variable(c, &sigma))],
            &one,
        );
    }
    let b = Prepared::variable(c, &p.b);
    let v1 = Prepared::variable(c, &p.v1);
    let v2 = Prepared::variable(c, &p.v2);
    equation(&[(&p.a, &b)], folded[0].value());
    equation(&[(&p.a, &v1), (&p.w1, &b)], folded[1].value());
    equation(&[(&p.a, &v2), (&p.w2, &b)], folded[2].value());
    equation(&[(&p.c, &v1)], folded[3].value());
    equation(&[(&p.c, &v2)], folded[4].value());
    assert_eq!(lhs.len(), 10);
    assert_eq!(pairs_count, 18);
    e.terminal_lhs = lhs;
    e.terminal_rhs = rhs;
    e.miller_terms = pairs_count;
    Ok(())
}
