//! Raw private coordinates and inverse advice from typed native transcript replay.
use super::{
    circuit::AdvicePlan,
    native,
    transcript::NativeTranscript,
    trust::TrustedBundle,
    wire::{self, Aggregate},
};
use crate::{
    extension::{Element, Fp, Fp2},
    group::Point,
    trace::WitnessFiller,
};
use ark04_ff::{Field, PrimeField};
use snarkpack_native::Transcript;

/// Replay only the public protocol schedule. No native verification result or RNG.
pub fn replay(
    trust: &TrustedBundle,
    publics: &[u64],
    p: &Aggregate,
) -> wire::Result<NativeTranscript> {
    if p.n != trust.n() || p.rounds.len() != wire::batch(trust.n())? {
        return Err("aggregate shape");
    }
    let mut t = NativeTranscript::new(trust, publics)?;
    t.append_gt_pair(b"AB-commitment", (&native::gt(p.d1), &native::gt(p.d2)));
    t.append_gt_pair(b"C-commitment", (&native::gt(p.t1), &native::gt(p.t2)));
    t.challenge_scalar(b"r-random-fiatshamir");
    t.append_gt(b"inner-product-ab", &native::gt(p.z));
    t.append_g1(b"comm-c", &native::g1(p.q));
    let mut previous = t.challenge_scalar(b"first-challenge");
    for r in &p.rounds {
        t.append_scalar(b"c_inv", &previous);
        t.append_gt(b"zab_l", &native::gt(r.zl));
        t.append_gt(b"zab_r", &native::gt(r.zr));
        t.append_g1(b"zc_l", &native::g1(r.ql));
        t.append_g1(b"zc_r", &native::g1(r.qr));
        t.append_gt_pair(b"tab_l", (&native::gt(r.d1l), &native::gt(r.d2l)));
        t.append_gt_pair(b"tab_r", (&native::gt(r.d1r), &native::gt(r.d2r)));
        t.append_gt_pair(b"tuc_l", (&native::gt(r.t1l), &native::gt(r.t2l)));
        t.append_gt_pair(b"tuc_r", (&native::gt(r.t1r), &native::gt(r.t2r)));
        previous = t.challenge_scalar(b"challenge_i");
    }
    t.append_scalar(b"c_inv", &previous.inverse().ok_or("zero transcript coin")?);
    t.append_g1(b"final-a", &native::g1(p.a));
    t.append_g2(b"final-b", &native::g2(p.b));
    t.append_g1(b"final-c", &native::g1(p.c));
    let ell = t.challenge_scalar(b"gipa-extra-link");
    t.append_scalar(b"kzg-challenge", &ell);
    t.append_g2(b"vkey0", &native::g2(p.v1));
    t.append_g2(b"vkey1", &native::g2(p.v2));
    t.append_g1(b"wkey0", &native::g1(p.w1));
    t.append_g1(b"wkey1", &native::g1(p.w2));
    t.append_g1(b"final-a", &native::g1(p.a));
    t.append_g2(b"final-b", &native::g2(p.b));
    t.append_g1(b"final-c", &native::g1(p.c));
    t.challenge_scalar(b"z-challenge");
    Ok(t)
}
fn g1(w: &mut WitnessFiller, target: &Point<Fp>, value: wire::G1) {
    // Wire identity is (0,0), independent of Ark's internal infinity coordinates.
    for (i, v) in target.wires().into_iter().zip(&value.words()[1..]) {
        w[i] = *v;
    }
}
fn g2(w: &mut WitnessFiller, target: &Point<Fp2>, value: wire::G2) {
    for (i, v) in target.wires().into_iter().zip(&value.words()[1..]) {
        w[i] = *v;
    }
}
impl AdvicePlan {
    pub(crate) fn validate_trust(&self, trust: &TrustedBundle) -> wire::Result<()> {
        if trust.statement(&vec![0; 4 * trust.n() * trust.l()])? != self.trust_statement {
            return Err("circuit caller trust mismatch");
        }
        Ok(())
    }
    pub(crate) fn validate(
        &self,
        trust: &TrustedBundle,
        publics: &[u64],
        p: &Aggregate,
    ) -> wire::Result<()> {
        self.validate_trust(trust)?;
        trust.publics(publics)?;
        if p.n != trust.n() || p.rounds.len() != wire::batch(trust.n())? {
            return Err("aggregate shape");
        }
        Ok(())
    }
    /// Populate the only free wires. The trace computes every other value.
    pub fn populate(
        &self,
        trust: &TrustedBundle,
        publics: &[u64],
        p: &Aggregate,
        w: &mut WitnessFiller,
    ) -> wire::Result<()> {
        self.validate(trust, publics, p)?;
        self.populate_validated(trust, publics, p, w)
    }

    /// Populate free wires when `(trust, publics, p)` has already passed `self.validate`.
    pub(crate) fn populate_validated(
        &self,
        trust: &TrustedBundle,
        publics: &[u64],
        p: &Aggregate,
        w: &mut WitnessFiller,
    ) -> wire::Result<()> {
        let transcript = replay(trust, publics, p)?;
        self.publics.populate_limbs(w, publics);
        let out = &self.aggregate;
        for (target, value) in [
            (&out.d1, p.d1),
            (&out.d2, p.d2),
            (&out.t1, p.t1),
            (&out.t2, p.t2),
            (&out.z, p.z),
        ] {
            target.value().populate(w, value.value());
        }
        for (a, v) in [
            (&out.q, p.q),
            (&out.a, p.a),
            (&out.c, p.c),
            (&out.w1, p.w1),
            (&out.w2, p.w2),
            (&out.pi_w1, p.pi_w1),
            (&out.pi_w2, p.pi_w2),
        ] {
            g1(w, a, v);
        }
        for (a, v) in [
            (&out.b, p.b),
            (&out.v1, p.v1),
            (&out.v2, p.v2),
            (&out.pi_v1, p.pi_v1),
            (&out.pi_v2, p.pi_v2),
        ] {
            g2(w, a, v);
        }
        for (a, r) in out.rounds.iter().zip(&p.rounds) {
            for (a, v) in [
                (&a.zl, r.zl),
                (&a.zr, r.zr),
                (&a.d1l, r.d1l),
                (&a.d2l, r.d2l),
                (&a.d1r, r.d1r),
                (&a.d2r, r.d2r),
                (&a.t1l, r.t1l),
                (&a.t2l, r.t2l),
                (&a.t1r, r.t1r),
                (&a.t2r, r.t2r),
            ] {
                a.value().populate(w, v.value());
            }
            g1(w, &a.ql, r.ql);
            g1(w, &a.qr, r.qr);
        }
        let challenges = transcript.challenges();
        for (target, coin) in std::iter::once((&self.rho_inverse, &challenges[0])).chain(
            self.coin_inverses
                .iter()
                .zip(&challenges[2..2 + out.rounds.len()]),
        ) {
            let value = ark04_bn254::Fr::from_bigint(ark04_ff::BigInt(coin.scalar))
                .ok_or("noncanonical replay coin")?;
            target.populate_limbs(
                w,
                &value.inverse().ok_or("zero replay coin")?.into_bigint().0,
            );
        }
        Ok(())
    }
}
