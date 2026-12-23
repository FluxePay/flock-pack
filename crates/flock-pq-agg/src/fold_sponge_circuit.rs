//! In-circuit 8-wave `Poseidon2-Q64` Duplex Sponge GKR verifier (`154` active checkpoints × `8`
//! waves = `1,232 >= 1,225` perms/slot) matching `fluxe_batch_statement::fold_sponge::verify_fold_sponge_gkr`
//! bit-for-bit.
//!
//! Public-input word absorptions (`AbsorbSource::PubWord(0..21)`, which occur in fixed waves
//! `1, 2, 3`) are exposed as batch-invariant [`SpongePubWordBinding`] public inputs verified
//! natively by the outer Stage-B verifier in `< 1 ms` with zero extra Stage-B dense words.

use flock_field::F128;
use fluxe_batch_statement::config::{FluxeBaseField, FluxeExtField};
use fluxe_batch_statement::field::eq_eval_table;
use fluxe_batch_statement::fold_sponge::{
    AbsorbSource, FoldSpongeSchedule, FoldSpongeScheduleV3, SqueezeTarget,
};
use fluxe_batch_statement::poseidon2::{
    POSEIDON2_V3_RATE, POSEIDON2_V3_WIDTH, POSEIDON2_WIDTH,
};
use fluxe_batch_statement::v2_layout::{
    P2_SPONGE_ACTIVE_CKPTS, P2_SPONGE_ACTIVE_CKPTS_V3, P2_SPONGE_CKPTS, P2_SPONGE_CKPTS_V3,
    P2_SPONGE_CKPT_VARS, P2_SPONGE_CKPT_VARS_V3, P2_SPONGE_WAVES, P2_SPONGE_WAVES_V3, RANGE_U0_I,
    V3_OFF_H_FOLD, V3_OFF_P2_CKPT, V3_OFF_RHO_BITS, V3_OFF_U_DERIVED, V_OFF_H_FOLD,
    V_OFF_P2_CKPT, V_OFF_RHO_BITS, V_OFF_U_DERIVED,
};
use jolt_field::{Ring, Zero};
use pq_wire::PublicInputs;

use crate::circuit::{BuildMode, TraceBuilder};
use crate::coupling::Fp64Ext2;
use crate::poseidon2_gkr_circuit::{
    verify_poseidon2_gkr_weighted_circuit, verify_poseidon2_v3_gkr_weighted_circuit,
};
use crate::sponge_circuit::{
    CircuitExt2, KeccakSpongeCircuit, build_eq_table_circuit, eval_eq_circuit, fp64_pow_nat,
};
use crate::tables::FP64_MODULUS;

/// Sparse linear claim on late group `V`:
/// `sum_{slot} eq(slot_pt, slot) * sum_{(cell, w)} w * V[slot, cell] == target`.
#[derive(Clone)]
pub(crate) struct SparseVClaim {
    pub slot_pt: Vec<CircuitExt2>,
    pub entries: Vec<(usize, CircuitExt2)>,
    pub target: CircuitExt2,
}

/// Structured linear claim on early group `G` emitted by `verify_fold_sponge_gkr_circuit`.
#[derive(Clone)]
pub(crate) enum SpongeGClaim {
    /// Squeeze `HFold` binding `G` slice `7` (`4` 64-bit words):
    /// `sum_{slot} eq(slot_pt, slot) * sum_{l=0}^3 word_w[l] * sum_{b=0}^{63} 2^b * G[slot, 7, 64*l + b] == target`.
    HFold {
        slot_pt: Vec<CircuitExt2>,
        word_weights: [CircuitExt2; 4],
        target: CircuitExt2,
    },
    /// Absorb `U1Derived` binding `G` slices `SLICE_U0_I_START..+16`:
    /// `sum_{slot} eq(slot_pt, slot) * sum_{(idx, w)} w * (-inv256) * sum_{p=0}^7 wp[p] * G[slot, u0(idx, p)] == target`.
    U1Derived {
        slot_pt: Vec<CircuitExt2>,
        /// `(idx in 0..512, coeff)` where `coeff = eq_c[c] * w_in[lane]`.
        entries: Vec<(usize, CircuitExt2)>,
        target: CircuitExt2,
    },
}

/// Public-input binding for one duplex sponge wave that absorbs `AbsorbSource::PubWord(0..21)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpongePubWordBinding {
    pub wave: usize,
    pub r_slot: Vec<Fp64Ext2>,
    pub word_weights: [Fp64Ext2; 21],
    pub v_pub_eval: Fp64Ext2,
}

impl SpongePubWordBinding {
    /// Native `O(N)` Stage-B verifier check against `pubs` (`< 1 ms` at `N = 65,536`).
    pub fn verify_against_pubs(&self, pubs: &[PublicInputs]) -> bool {
        let n = pubs.len();
        let log_n = n.ilog2() as usize;
        if self.r_slot.len() != log_n {
            return false;
        }
        let r_jolt: Vec<FluxeExtField> = self
            .r_slot
            .iter()
            .map(|e| {
                FluxeExtField::new(FluxeBaseField::from_u64(e.c0), FluxeBaseField::from_u64(e.c1))
            })
            .collect();
        let eq_s = eq_eval_table(&r_jolt);
        let ww_jolt: [FluxeExtField; 21] = std::array::from_fn(|w| {
            FluxeExtField::new(
                FluxeBaseField::from_u64(self.word_weights[w].c0),
                FluxeBaseField::from_u64(self.word_weights[w].c1),
            )
        });
        let mut acc = FluxeExtField::zero();
        for (slot, pub_i) in pubs.iter().enumerate() {
            let words = FoldSpongeSchedule::pub_words(pub_i);
            let mut local = FluxeExtField::zero();
            for w in 0..21 {
                if ww_jolt[w] != FluxeExtField::zero() {
                    local += ww_jolt[w] * FluxeExtField::new(words[w], FluxeBaseField::zero());
                }
            }
            acc += eq_s[slot] * local;
        }
        let exp = Fp64Ext2::new(acc.c0().to_canonical_u64(), acc.c1().to_canonical_u64());
        exp == self.v_pub_eval
    }
}

/// Helper: bind a `CircuitExt2` value to two Stage-B public inputs `(c0, c1)`.
#[inline]
pub(crate) fn bind_ext2_as_public(tb: &mut TraceBuilder<'_>, val: CircuitExt2) -> Fp64Ext2 {
    let v = val.val(tb);
    let p0 = tb.pub_input(F128::new(v.c0, 0));
    let p1 = tb.pub_input(F128::new(v.c1, 0));
    tb.assert_eq_wires(val.c0, p0);
    tb.assert_eq_wires(val.c1, p1);
    v
}

/// Helper: allocate a fresh canonical `CircuitExt2` bound to Stage-B public inputs `(c0, c1)`.
#[inline]
pub(crate) fn alloc_public_ext2(tb: &mut TraceBuilder<'_>, val: Fp64Ext2) -> CircuitExt2 {
    let c0 = tb.pub_input(F128::new(val.c0, 0));
    let c1 = tb.pub_input(F128::new(val.c1, 0));
    CircuitExt2 { c0, c1 }
}

/// Output of [`verify_fold_sponge_gkr_circuit`].
pub(crate) struct FoldSpongeCircuitOutput {
    pub v_claims: Vec<SparseVClaim>,
    pub g_claims: Vec<SpongeGClaim>,
    pub pub_bindings: Vec<SpongePubWordBinding>,
}

/// Complete in-circuit verifier matching `fluxe_batch_statement::fold_sponge::verify_fold_sponge_gkr`
/// bit-for-bit!
///
/// When `pubs` is `Some(pubs)`, computes honest `v_pub_eval` for each wave that absorbs
/// `AbsorbSource::PubWord`; when `pubs` is `None` (`VerifierShape` mode), uses `0` so the compiled
/// shape is 100% batch-invariant!
pub(crate) fn verify_fold_sponge_gkr_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    sched: &FoldSpongeSchedule,
    pubs_opt: Option<&[PublicInputs]>,
    log_n: usize,
) -> FoldSpongeCircuitOutput {
    let log_m = P2_SPONGE_CKPT_VARS + log_n;
    let one_c = CircuitExt2::one(tb);
    let zero_c = CircuitExt2::zero(tb);

    let r_c_top = ks.challenge_ext2(tb, P2_SPONGE_CKPT_VARS);
    let r_slot_top = ks.challenge_ext2(tb, log_n);
    let alpha_ckpt = ks.challenge_ext2(tb, 1)[0];
    let r_slot_sq = ks.challenge_ext2(tb, log_n);
    let gamma_sq = ks.challenge_ext2(tb, 1)[0];

    let mut v_claims: Vec<SparseVClaim> = Vec::with_capacity(24);
    let mut g_claims: Vec<SpongeGClaim> = Vec::with_capacity(12);
    let mut pub_bindings: Vec<SpongePubWordBinding> = Vec::with_capacity(4);

    // Precompute `alpha_ckpt^{0..11}`
    let mut chain_lane_w = [one_c; POSEIDON2_WIDTH];
    for l in 1..POSEIDON2_WIDTH {
        chain_lane_w[l] = CircuitExt2::mul(tb, chain_lane_w[l - 1], alpha_ckpt);
    }

    // 0. `S_ckpt[slot, 0] == sched.init_state`
    {
        let mut entries = Vec::with_capacity(POSEIDON2_WIDTH);
        let mut init_target = zero_c;
        for l in 0..POSEIDON2_WIDTH {
            let p = chain_lane_w[l];
            entries.push((V_OFF_P2_CKPT + l, p));
            let s_l = sched.init_state[l].to_canonical_u64();
            if s_l != 0 {
                let sc = tb.pub_const(F128::new(s_l, 0));
                let t = CircuitExt2::mul_scalar(tb, p, sc);
                init_target = CircuitExt2::add(tb, init_target, t);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: r_slot_top.clone(),
            entries,
            target: init_target,
        });
    }

    let eq_c_top = build_eq_table_circuit(tb, &r_c_top);
    let mut chain_c_weights: [CircuitExt2; P2_SPONGE_CKPTS] = std::array::from_fn(|c| {
        if c + 1 < P2_SPONGE_ACTIVE_CKPTS {
            eq_c_top[c]
        } else {
            zero_c
        }
    });
    let mut chain_slot_pt = r_slot_top.clone();

    // Top checkpoint claim on `V[V_OFF_P2_CKPT + (c+1)*12 + l]`
    let mut chain_claim = {
        let mut entries = Vec::with_capacity((P2_SPONGE_ACTIVE_CKPTS - 1) * POSEIDON2_WIDTH);
        for c in 0..(P2_SPONGE_ACTIVE_CKPTS - 1) {
            let wc = chain_c_weights[c];
            let base = V_OFF_P2_CKPT + (c + 1) * POSEIDON2_WIDTH;
            for l in 0..POSEIDON2_WIDTH {
                let w = CircuitExt2::mul(tb, wc, chain_lane_w[l]);
                entries.push((base + l, w));
            }
        }
        let msg = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
        v_claims.push(SparseVClaim {
            slot_pt: chain_slot_pt.clone(),
            entries,
            target: msg,
        });
        msg
    };

    let inv256_u64 = fp64_pow_nat(256, FP64_MODULUS - 2);
    let inv256_w = tb.pub_const(F128::new(inv256_u64, 0));
    let offset_u0_inv256_u64 = crate::tables::fp64_mul(RANGE_U0_I.neg_bound as u64, inv256_u64);
    let offset_u0_inv256_w = tb.pub_const(F128::new(offset_u0_inv256_u64, 0));

    for wave in (0..P2_SPONGE_WAVES).rev() {
        // Build squeeze target weights for `wave` (identical order to `build_wave_squeeze_weights`)
        let mut sq_top_entries: Vec<(usize, usize, CircuitExt2)> = Vec::new();
        let mut sq_v_entries: Vec<(usize, CircuitExt2)> = Vec::new();
        let mut sq_g_hfold = [zero_c; 4];
        let mut has_sq_v = false;
        let mut has_sq_g = false;

        let mut pow = gamma_sq;
        for ev in &sched.squeezes {
            if ev.perm_idx % P2_SPONGE_WAVES != wave {
                continue;
            }
            let c = ev.perm_idx / P2_SPONGE_WAVES;
            match ev.target {
                SqueezeTarget::VCell(cell) => {
                    sq_top_entries.push((c, ev.lane, pow));
                    sq_v_entries.push((cell, pow));
                    has_sq_v = true;
                    pow = CircuitExt2::mul(tb, pow, gamma_sq);
                }
                SqueezeTarget::RhoLimb(m) => {
                    sq_top_entries.push((c, ev.lane, pow));
                    let base = V_OFF_RHO_BITS + m * 64;
                    let mut wb = pow;
                    for b in 0..64usize {
                        sq_v_entries.push((base + b, wb));
                        if b + 1 < 64 {
                            wb = CircuitExt2::add(tb, wb, wb);
                        }
                    }
                    has_sq_v = true;
                    pow = CircuitExt2::mul(tb, pow, gamma_sq);
                }
                SqueezeTarget::HFold(l) => {
                    let p_v = pow;
                    pow = CircuitExt2::mul(tb, pow, gamma_sq);
                    let p_g = pow;
                    pow = CircuitExt2::mul(tb, pow, gamma_sq);
                    let sum_vg = CircuitExt2::add(tb, p_v, p_g);
                    sq_top_entries.push((c, ev.lane, sum_vg));
                    sq_v_entries.push((V_OFF_H_FOLD + l, p_v));
                    sq_g_hfold[l] = CircuitExt2::add(tb, sq_g_hfold[l], p_g);
                    has_sq_v = true;
                    has_sq_g = true;
                }
            }
        }

        let sq_msg = ks.receive_ext2_group(tb, proof_bytes, 2);
        if has_sq_v {
            v_claims.push(SparseVClaim {
                slot_pt: r_slot_sq.clone(),
                entries: sq_v_entries,
                target: sq_msg[0],
            });
        }
        if has_sq_g {
            g_claims.push(SpongeGClaim::HFold {
                slot_pt: r_slot_sq.clone(),
                word_weights: sq_g_hfold,
                target: sq_msg[1],
            });
        }

        let out_claim_w = {
            let s = CircuitExt2::add(tb, chain_claim, sq_msg[0]);
            CircuitExt2::add(tb, s, sq_msg[1])
        };

        let res = verify_poseidon2_gkr_weighted_circuit(
            tb,
            ks,
            proof_bytes,
            log_m,
            out_claim_w,
            |tb, pt_lsb| {
                let (pt_c, pt_slot) = pt_lsb.split_at(P2_SPONGE_CKPT_VARS);
                let eq_pt_c = build_eq_table_circuit(tb, pt_c);
                let mut c_ch_dot = zero_c;
                let active_chain = if wave == P2_SPONGE_WAVES - 1 {
                    P2_SPONGE_ACTIVE_CKPTS - 1
                } else {
                    P2_SPONGE_CKPTS
                };
                for c in 0..active_chain {
                    let t = CircuitExt2::mul(tb, eq_pt_c[c], chain_c_weights[c]);
                    c_ch_dot = CircuitExt2::add(tb, c_ch_dot, t);
                }
                let mut sq_dot = [zero_c; POSEIDON2_WIDTH];
                for &(c, l, w) in &sq_top_entries {
                    let t = CircuitExt2::mul(tb, eq_pt_c[c], w);
                    sq_dot[l] = CircuitExt2::add(tb, sq_dot[l], t);
                }
                let es_ch_raw = eval_eq_circuit(tb, &chain_slot_pt, pt_slot);
                let es_ch = CircuitExt2::mul(tb, es_ch_raw, c_ch_dot);
                let es_sq = eval_eq_circuit(tb, &r_slot_sq, pt_slot);
                std::array::from_fn(|l| {
                    let t0 = CircuitExt2::mul(tb, es_ch, chain_lane_w[l]);
                    let t1 = CircuitExt2::mul(tb, es_sq, sq_dot[l]);
                    CircuitExt2::add(tb, t0, t1)
                })
            },
        );

        let (r_c_w, r_slot_w) = res.input_point_lsb.split_at(P2_SPONGE_CKPT_VARS);
        let eq_c_w = build_eq_table_circuit(tb, r_c_w);

        // Evaluate wave absorb delta weights (`eval_wave_delta_weights`)!
        let mut dv_entries: Vec<(usize, CircuitExt2)> = Vec::new();
        let mut dg_u1_entries: Vec<(usize, CircuitExt2)> = Vec::new();
        let mut d_const_fixed = zero_c;
        let mut pub_word_weights = [zero_c; 21];
        let mut has_pub_word = false;

        // Precompute `eq_c_w[c] * res.input_lane_weights[lane]` on demand for active `(c, lane)`!
        let mut coeff_cache: Vec<Option<CircuitExt2>> = vec![None; P2_SPONGE_ACTIVE_CKPTS * 8];
        for ev in &sched.absorbs {
            if ev.perm_idx % P2_SPONGE_WAVES != wave {
                continue;
            }
            let c = ev.perm_idx / P2_SPONGE_WAVES;
            let key = c * 8 + ev.lane;
            let coeff = match coeff_cache[key] {
                Some(v) => v,
                None => {
                    let v = CircuitExt2::mul(tb, eq_c_w[c], res.input_lane_weights[ev.lane]);
                    coeff_cache[key] = Some(v);
                    v
                }
            };
            match ev.source {
                AbsorbSource::Const(fp) => {
                    let v_u64 = fp.to_canonical_u64();
                    if v_u64 != 0 {
                        let cw = tb.pub_const(F128::new(v_u64, 0));
                        let t = CircuitExt2::mul_scalar(tb, coeff, cw);
                        d_const_fixed = CircuitExt2::add(tb, d_const_fixed, t);
                    }
                }
                AbsorbSource::PubWord(w) => {
                    pub_word_weights[w] = CircuitExt2::add(tb, pub_word_weights[w], coeff);
                    has_pub_word = true;
                }
                AbsorbSource::VCell(cell) => {
                    dv_entries.push((cell, coeff));
                }
                AbsorbSource::U1Derived(idx) => {
                    let c_inv = CircuitExt2::mul_scalar(tb, coeff, inv256_w);
                    dv_entries.push((V_OFF_U_DERIVED + idx, c_inv));
                    let c_off = CircuitExt2::mul_scalar(tb, coeff, offset_u0_inv256_w);
                    d_const_fixed = CircuitExt2::add(tb, d_const_fixed, c_off);
                    dg_u1_entries.push((idx, coeff));
                }
            }
        }

        // If this wave absorbs `PubWord`, expose `(r_slot_w, pub_word_weights, v_pub_eval)` as
        // Stage-B public inputs verified natively in `verify_stage_b_v2` (0 extra dense words)!
        let d_pub_const = if has_pub_word {
            let r_slot_pub: Vec<Fp64Ext2> = r_slot_w
                .iter()
                .map(|&x| bind_ext2_as_public(tb, x))
                .collect();
            let ww_pub: [Fp64Ext2; 21] =
                std::array::from_fn(|w| bind_ext2_as_public(tb, pub_word_weights[w]));

            let v_pub_val = if let (Some(pubs), true) = (pubs_opt, tb.mode != BuildMode::VerifierShape)
            {
                let r_jolt: Vec<FluxeExtField> = r_slot_pub
                    .iter()
                    .map(|e| {
                        FluxeExtField::new(
                            FluxeBaseField::from_u64(e.c0),
                            FluxeBaseField::from_u64(e.c1),
                        )
                    })
                    .collect();
                let eq_s = eq_eval_table(&r_jolt);
                let ww_jolt: [FluxeExtField; 21] = std::array::from_fn(|w| {
                    FluxeExtField::new(
                        FluxeBaseField::from_u64(ww_pub[w].c0),
                        FluxeBaseField::from_u64(ww_pub[w].c1),
                    )
                });
                let mut acc = FluxeExtField::zero();
                for (slot, pub_i) in pubs.iter().enumerate() {
                    let words = FoldSpongeSchedule::pub_words(pub_i);
                    let mut local = FluxeExtField::zero();
                    for w in 0..21 {
                        if ww_jolt[w] != FluxeExtField::zero() {
                            local +=
                                ww_jolt[w] * FluxeExtField::new(words[w], FluxeBaseField::zero());
                        }
                    }
                    acc += eq_s[slot] * local;
                }
                Fp64Ext2::new(acc.c0().to_canonical_u64(), acc.c1().to_canonical_u64())
            } else {
                Fp64Ext2::ZERO
            };
            let v_pub_c = alloc_public_ext2(tb, v_pub_val);
            pub_bindings.push(SpongePubWordBinding {
                wave,
                r_slot: r_slot_pub,
                word_weights: ww_pub,
                v_pub_eval: v_pub_val,
            });
            CircuitExt2::add(tb, d_const_fixed, v_pub_c)
        } else {
            d_const_fixed
        };

        let d_msg = ks.receive_ext2_group(tb, proof_bytes, 2);
        if !dv_entries.is_empty() {
            v_claims.push(SparseVClaim {
                slot_pt: r_slot_w.to_vec(),
                entries: dv_entries,
                target: d_msg[0],
            });
        }
        if !dg_u1_entries.is_empty() {
            g_claims.push(SpongeGClaim::U1Derived {
                slot_pt: r_slot_w.to_vec(),
                entries: dg_u1_entries,
                target: d_msg[1],
            });
        }

        let prev_claim = {
            let s0 = CircuitExt2::add(tb, d_pub_const, d_msg[0]);
            let s1 = CircuitExt2::add(tb, s0, d_msg[1]);
            CircuitExt2::sub(tb, res.input_claim, s1)
        };

        if wave > 0 {
            chain_c_weights = std::array::from_fn(|c| eq_c_w[c]);
            chain_slot_pt = r_slot_w.to_vec();
            chain_lane_w = res.input_lane_weights;
            chain_claim = prev_claim;
        } else {
            let mut ckpt_entries = Vec::with_capacity(P2_SPONGE_ACTIVE_CKPTS * POSEIDON2_WIDTH);
            for c in 0..P2_SPONGE_ACTIVE_CKPTS {
                let wc = eq_c_w[c];
                let base = V_OFF_P2_CKPT + c * POSEIDON2_WIDTH;
                for l in 0..POSEIDON2_WIDTH {
                    let w = CircuitExt2::mul(tb, wc, res.input_lane_weights[l]);
                    ckpt_entries.push((base + l, w));
                }
            }
            v_claims.push(SparseVClaim {
                slot_pt: r_slot_w.to_vec(),
                entries: ckpt_entries,
                target: prev_claim,
            });
        }
    }

    FoldSpongeCircuitOutput {
        v_claims,
        g_claims,
        pub_bindings,
    }
}

/// Complete in-circuit Wave-3 (`t = 24, rate = 20, cap = 4`, `8` waves × `64` ckpts = `512` perms/slot)
/// verifier matching `fluxe_batch_statement::fold_sponge::verify_fold_sponge_v3_gkr` bit-for-bit!
pub(crate) fn verify_fold_sponge_v3_gkr_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    sched: &FoldSpongeScheduleV3,
    pubs_opt: Option<&[PublicInputs]>,
    log_n: usize,
) -> FoldSpongeCircuitOutput {
    let log_m = P2_SPONGE_CKPT_VARS_V3 + log_n;
    let one_c = CircuitExt2::one(tb);
    let zero_c = CircuitExt2::zero(tb);

    let r_c_top = ks.challenge_ext2(tb, P2_SPONGE_CKPT_VARS_V3);
    let r_slot_top = ks.challenge_ext2(tb, log_n);
    let alpha_ckpt = ks.challenge_ext2(tb, 1)[0];
    let r_slot_sq = ks.challenge_ext2(tb, log_n);
    let gamma_sq = ks.challenge_ext2(tb, 1)[0];

    let mut v_claims: Vec<SparseVClaim> = Vec::with_capacity(24);
    let mut g_claims: Vec<SpongeGClaim> = Vec::with_capacity(12);
    let mut pub_bindings: Vec<SpongePubWordBinding> = Vec::with_capacity(4);

    // Precompute `alpha_ckpt^{0..23}`
    let mut chain_lane_w = [one_c; POSEIDON2_V3_WIDTH];
    for l in 1..POSEIDON2_V3_WIDTH {
        chain_lane_w[l] = CircuitExt2::mul(tb, chain_lane_w[l - 1], alpha_ckpt);
    }

    // 0. `S_ckpt[slot, 0] == sched.init_state`
    {
        let mut entries = Vec::with_capacity(POSEIDON2_V3_WIDTH);
        let mut init_target = zero_c;
        for l in 0..POSEIDON2_V3_WIDTH {
            let p = chain_lane_w[l];
            entries.push((V3_OFF_P2_CKPT + l, p));
            let s_l = sched.init_state[l].to_canonical_u64();
            if s_l != 0 {
                let sc = tb.pub_const(F128::new(s_l, 0));
                let t = CircuitExt2::mul_scalar(tb, p, sc);
                init_target = CircuitExt2::add(tb, init_target, t);
            }
        }
        v_claims.push(SparseVClaim {
            slot_pt: r_slot_top.clone(),
            entries,
            target: init_target,
        });
    }

    let eq_c_top = build_eq_table_circuit(tb, &r_c_top);
    let mut chain_c_weights: [CircuitExt2; P2_SPONGE_CKPTS_V3] = std::array::from_fn(|c| {
        if c + 1 < P2_SPONGE_ACTIVE_CKPTS_V3 {
            eq_c_top[c]
        } else {
            zero_c
        }
    });
    let mut chain_slot_pt = r_slot_top.clone();

    let mut chain_claim = {
        let mut entries = Vec::with_capacity((P2_SPONGE_ACTIVE_CKPTS_V3 - 1) * POSEIDON2_V3_WIDTH);
        for c in 0..(P2_SPONGE_ACTIVE_CKPTS_V3 - 1) {
            let wc = chain_c_weights[c];
            let base = V3_OFF_P2_CKPT + (c + 1) * POSEIDON2_V3_WIDTH;
            for l in 0..POSEIDON2_V3_WIDTH {
                let w = CircuitExt2::mul(tb, wc, chain_lane_w[l]);
                entries.push((base + l, w));
            }
        }
        let msg = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
        v_claims.push(SparseVClaim {
            slot_pt: chain_slot_pt.clone(),
            entries,
            target: msg,
        });
        msg
    };

    let inv256_u64 = fp64_pow_nat(256, FP64_MODULUS - 2);
    let inv256_w = tb.pub_const(F128::new(inv256_u64, 0));
    let offset_u0_inv256_u64 = crate::tables::fp64_mul(RANGE_U0_I.neg_bound as u64, inv256_u64);
    let offset_u0_inv256_w = tb.pub_const(F128::new(offset_u0_inv256_u64, 0));

    for wave in (0..P2_SPONGE_WAVES_V3).rev() {
        let mut sq_top_entries: Vec<(usize, usize, CircuitExt2)> = Vec::new();
        let mut sq_v_entries: Vec<(usize, CircuitExt2)> = Vec::new();
        let mut sq_g_hfold = [zero_c; 4];
        let mut has_sq_v = false;
        let mut has_sq_g = false;

        let mut pow = gamma_sq;
        for ev in &sched.squeezes {
            if ev.perm_idx % P2_SPONGE_WAVES_V3 != wave {
                continue;
            }
            let c = ev.perm_idx / P2_SPONGE_WAVES_V3;
            match ev.target {
                SqueezeTarget::VCell(cell) => {
                    sq_top_entries.push((c, ev.lane, pow));
                    sq_v_entries.push((cell, pow));
                    has_sq_v = true;
                    pow = CircuitExt2::mul(tb, pow, gamma_sq);
                }
                SqueezeTarget::RhoLimb(m) => {
                    sq_top_entries.push((c, ev.lane, pow));
                    let base = V3_OFF_RHO_BITS + m * 64;
                    let mut wb = pow;
                    for b in 0..64usize {
                        sq_v_entries.push((base + b, wb));
                        if b + 1 < 64 {
                            wb = CircuitExt2::add(tb, wb, wb);
                        }
                    }
                    has_sq_v = true;
                    pow = CircuitExt2::mul(tb, pow, gamma_sq);
                }
                SqueezeTarget::HFold(l) => {
                    let p_v = pow;
                    pow = CircuitExt2::mul(tb, pow, gamma_sq);
                    let p_g = pow;
                    pow = CircuitExt2::mul(tb, pow, gamma_sq);
                    let sum_vg = CircuitExt2::add(tb, p_v, p_g);
                    sq_top_entries.push((c, ev.lane, sum_vg));
                    sq_v_entries.push((V3_OFF_H_FOLD + l, p_v));
                    sq_g_hfold[l] = CircuitExt2::add(tb, sq_g_hfold[l], p_g);
                    has_sq_v = true;
                    has_sq_g = true;
                }
            }
        }

        let sq_msg = ks.receive_ext2_group(tb, proof_bytes, 2);
        if has_sq_v {
            v_claims.push(SparseVClaim {
                slot_pt: r_slot_sq.clone(),
                entries: sq_v_entries,
                target: sq_msg[0],
            });
        }
        if has_sq_g {
            g_claims.push(SpongeGClaim::HFold {
                slot_pt: r_slot_sq.clone(),
                word_weights: sq_g_hfold,
                target: sq_msg[1],
            });
        }

        let out_claim_w = {
            let s = CircuitExt2::add(tb, chain_claim, sq_msg[0]);
            CircuitExt2::add(tb, s, sq_msg[1])
        };

        let res = verify_poseidon2_v3_gkr_weighted_circuit(
            tb,
            ks,
            proof_bytes,
            log_m,
            out_claim_w,
            |tb, pt_lsb| {
                let (pt_c, pt_slot) = pt_lsb.split_at(P2_SPONGE_CKPT_VARS_V3);
                let eq_pt_c = build_eq_table_circuit(tb, pt_c);
                let mut c_ch_dot = zero_c;
                let active_chain = if wave == P2_SPONGE_WAVES_V3 - 1 {
                    P2_SPONGE_ACTIVE_CKPTS_V3 - 1
                } else {
                    P2_SPONGE_CKPTS_V3
                };
                for c in 0..active_chain {
                    let t = CircuitExt2::mul(tb, eq_pt_c[c], chain_c_weights[c]);
                    c_ch_dot = CircuitExt2::add(tb, c_ch_dot, t);
                }
                let mut sq_dot = [zero_c; POSEIDON2_V3_WIDTH];
                for &(c, l, w) in &sq_top_entries {
                    let t = CircuitExt2::mul(tb, eq_pt_c[c], w);
                    sq_dot[l] = CircuitExt2::add(tb, sq_dot[l], t);
                }
                let es_ch_raw = eval_eq_circuit(tb, &chain_slot_pt, pt_slot);
                let es_ch = CircuitExt2::mul(tb, es_ch_raw, c_ch_dot);
                let es_sq = eval_eq_circuit(tb, &r_slot_sq, pt_slot);
                std::array::from_fn(|l| {
                    let t0 = CircuitExt2::mul(tb, es_ch, chain_lane_w[l]);
                    let t1 = CircuitExt2::mul(tb, es_sq, sq_dot[l]);
                    CircuitExt2::add(tb, t0, t1)
                })
            },
        );

        let (r_c_w, r_slot_w) = res.input_point_lsb.split_at(P2_SPONGE_CKPT_VARS_V3);
        let eq_c_w = build_eq_table_circuit(tb, r_c_w);

        let mut dv_entries: Vec<(usize, CircuitExt2)> = Vec::new();
        let mut dg_u1_entries: Vec<(usize, CircuitExt2)> = Vec::new();
        let mut d_const_fixed = zero_c;
        let mut pub_word_weights = [zero_c; 21];
        let mut has_pub_word = false;

        let mut coeff_cache: Vec<Option<CircuitExt2>> =
            vec![None; P2_SPONGE_ACTIVE_CKPTS_V3 * POSEIDON2_V3_RATE];
        for ev in &sched.absorbs {
            if ev.perm_idx % P2_SPONGE_WAVES_V3 != wave {
                continue;
            }
            let c = ev.perm_idx / P2_SPONGE_WAVES_V3;
            let key = c * POSEIDON2_V3_RATE + ev.lane;
            let coeff = match coeff_cache[key] {
                Some(v) => v,
                None => {
                    let v = CircuitExt2::mul(tb, eq_c_w[c], res.input_lane_weights[ev.lane]);
                    coeff_cache[key] = Some(v);
                    v
                }
            };
            match ev.source {
                AbsorbSource::Const(fp) => {
                    let v_u64 = fp.to_canonical_u64();
                    if v_u64 != 0 {
                        let cw = tb.pub_const(F128::new(v_u64, 0));
                        let t = CircuitExt2::mul_scalar(tb, coeff, cw);
                        d_const_fixed = CircuitExt2::add(tb, d_const_fixed, t);
                    }
                }
                AbsorbSource::PubWord(w) => {
                    pub_word_weights[w] = CircuitExt2::add(tb, pub_word_weights[w], coeff);
                    has_pub_word = true;
                }
                AbsorbSource::VCell(cell) => {
                    dv_entries.push((cell, coeff));
                }
                AbsorbSource::U1Derived(idx) => {
                    let c_inv = CircuitExt2::mul_scalar(tb, coeff, inv256_w);
                    dv_entries.push((V3_OFF_U_DERIVED + idx, c_inv));
                    let c_off = CircuitExt2::mul_scalar(tb, coeff, offset_u0_inv256_w);
                    d_const_fixed = CircuitExt2::add(tb, d_const_fixed, c_off);
                    dg_u1_entries.push((idx, coeff));
                }
            }
        }

        let d_pub_const = if has_pub_word {
            let r_slot_pub: Vec<Fp64Ext2> = r_slot_w
                .iter()
                .map(|&x| bind_ext2_as_public(tb, x))
                .collect();
            let ww_pub: [Fp64Ext2; 21] =
                std::array::from_fn(|w| bind_ext2_as_public(tb, pub_word_weights[w]));

            let v_pub_val =
                if let (Some(pubs), true) = (pubs_opt, tb.mode != BuildMode::VerifierShape) {
                    let r_jolt: Vec<FluxeExtField> = r_slot_pub
                        .iter()
                        .map(|e| {
                            FluxeExtField::new(
                                FluxeBaseField::from_u64(e.c0),
                                FluxeBaseField::from_u64(e.c1),
                            )
                        })
                        .collect();
                    let eq_s = eq_eval_table(&r_jolt);
                    let ww_jolt: [FluxeExtField; 21] = std::array::from_fn(|w| {
                        FluxeExtField::new(
                            FluxeBaseField::from_u64(ww_pub[w].c0),
                            FluxeBaseField::from_u64(ww_pub[w].c1),
                        )
                    });
                    let mut acc = FluxeExtField::zero();
                    for (slot, pub_i) in pubs.iter().enumerate() {
                        let words = FoldSpongeSchedule::pub_words(pub_i);
                        let mut local = FluxeExtField::zero();
                        for w in 0..21 {
                            if ww_jolt[w] != FluxeExtField::zero() {
                                local += ww_jolt[w]
                                    * FluxeExtField::new(words[w], FluxeBaseField::zero());
                            }
                        }
                        acc += eq_s[slot] * local;
                    }
                    Fp64Ext2::new(acc.c0().to_canonical_u64(), acc.c1().to_canonical_u64())
                } else {
                    Fp64Ext2::ZERO
                };
            let v_pub_c = alloc_public_ext2(tb, v_pub_val);
            pub_bindings.push(SpongePubWordBinding {
                wave,
                r_slot: r_slot_pub,
                word_weights: ww_pub,
                v_pub_eval: v_pub_val,
            });
            CircuitExt2::add(tb, d_const_fixed, v_pub_c)
        } else {
            d_const_fixed
        };

        let d_msg = ks.receive_ext2_group(tb, proof_bytes, 2);
        if !dv_entries.is_empty() {
            v_claims.push(SparseVClaim {
                slot_pt: r_slot_w.to_vec(),
                entries: dv_entries,
                target: d_msg[0],
            });
        }
        if !dg_u1_entries.is_empty() {
            g_claims.push(SpongeGClaim::U1Derived {
                slot_pt: r_slot_w.to_vec(),
                entries: dg_u1_entries,
                target: d_msg[1],
            });
        }

        let prev_claim = {
            let s0 = CircuitExt2::add(tb, d_pub_const, d_msg[0]);
            let s1 = CircuitExt2::add(tb, s0, d_msg[1]);
            CircuitExt2::sub(tb, res.input_claim, s1)
        };

        if wave > 0 {
            chain_c_weights = std::array::from_fn(|c| eq_c_w[c]);
            chain_slot_pt = r_slot_w.to_vec();
            chain_lane_w = res.input_lane_weights;
            chain_claim = prev_claim;
        } else {
            let mut ckpt_entries =
                Vec::with_capacity(P2_SPONGE_ACTIVE_CKPTS_V3 * POSEIDON2_V3_WIDTH);
            for c in 0..P2_SPONGE_ACTIVE_CKPTS_V3 {
                let wc = eq_c_w[c];
                let base = V3_OFF_P2_CKPT + c * POSEIDON2_V3_WIDTH;
                for l in 0..POSEIDON2_V3_WIDTH {
                    let w = CircuitExt2::mul(tb, wc, res.input_lane_weights[l]);
                    ckpt_entries.push((base + l, w));
                }
            }
            v_claims.push(SparseVClaim {
                slot_pt: r_slot_w.to_vec(),
                entries: ckpt_entries,
                target: prev_claim,
            });
        }
    }

    FoldSpongeCircuitOutput {
        v_claims,
        g_claims,
        pub_bindings,
    }
}
