//! In-circuit 3-wave non-chained `Poseidon2-Q64` (`t = 24, rate = 20, cap = 4`)
//! Transcript GKR verifier matching `fluxe_batch_statement::fold_sponge::verify_fold_sponge_gkr`
//! bit-for-bit:
//! - Wave 2 (Sequential, `128` ckpts, `ckpt_vars = 7`, `80` active perms): binds `V_OFF_P2_CKPT`,
//!   `SpongePubWordBinding` (`pubs`), squeezed/absorbed `VCell`s, and `SLICE_RHO_BITS`/`SLICE_SEED_C`
//!   in `G`, outputting `claim_l1`.
//! - Wave 1 (L1 Tree, `128` perms, `ckpt_vars = 7`, `100` active): reduces `claim_l1` to `claim_l0`.
//! - Wave 0 (L0 Tree, `512` perms, `ckpt_vars = 9`, `489` active): reduces `claim_l0` to leaf `V`
//!   claims and `U1Derived` `G` claim.
//!
//! Public-input word absorptions (`SeqAbsorbSource::PubWord(0..21)`) are exposed as a single
//! batch-invariant [`SpongePubWordBinding`] public input verified natively by the outer Stage-B
//! verifier in `< 1 ms` with zero extra Stage-B dense words.

use flock_field::F128;
use fluxe_batch_statement::config::{FluxeBaseField, FluxeExtField};
use fluxe_batch_statement::field::eq_eval_table;
use fluxe_batch_statement::fold_sponge::{
    FoldSpongeSchedule, L0Source, SeqAbsorbSource, SqueezeTarget,
};
use fluxe_batch_statement::layout::{
    P2_L0_PERMS, P2_L0_VARS, P2_L1_PERMS, P2_L1_VARS, P2_SEQ_CKPT_VARS, P2_SEQ_CKPTS, RANGE_U0_I,
    RHO_LIMB_COUNT, V_OFF_P2_CKPT, V_OFF_U_DERIVED,
};
use fluxe_batch_statement::poseidon2::{POSEIDON2_CAP, POSEIDON2_RATE, POSEIDON2_WIDTH};
use jolt_field::{Ring, Zero};
use pq_wire::PublicInputs;

use crate::circuit::{BuildMode, TraceBuilder};
use crate::poseidon2_gkr_circuit::verify_poseidon2_gkr_weighted_circuit;
use crate::sponge_circuit::{
    CircuitExt2, KeccakSpongeCircuit, build_eq_table_circuit, eval_eq_circuit, fp64_pow_nat,
};
use crate::tables::{FP64_MODULUS, Fp64Ext2};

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
    /// Wave-2 sequential squeeze binding `G` slices `SLICE_RHO_BITS_START..+9` (`36` limbs)
    /// and `SLICE_SEED_C` (`4` limbs):
    /// `sum_{slot} eq(slot_pt, slot) * (sum_{m=0}^{35} rho_w[m] * word_val(rho[m])
    ///  + sum_{w=0}^3 seed_w[w] * word_val(seed_c[w])) == target`.
    SeqSqueeze {
        slot_pt: Vec<CircuitExt2>,
        rho_limb_weights: [CircuitExt2; RHO_LIMB_COUNT],
        seed_c_limb_weights: [CircuitExt2; 4],
        target: CircuitExt2,
    },
    /// Wave-0 L0 leaf absorb `U1Derived` binding `G` slices `SLICE_U0_I_START..+16`:
    /// `sum_{slot} eq(slot_pt, slot) * sum_{(idx, w)} w * (-inv256) * sum_{p=0}^7 wp[p] * G[slot, u0(idx, p)] == target`.
    U1Derived {
        slot_pt: Vec<CircuitExt2>,
        /// `(idx in 0..512, coeff)` where `coeff = eq_p0[p] * w_in_0[lane]`.
        entries: Vec<(usize, CircuitExt2)>,
        target: CircuitExt2,
    },
}

/// Public-input binding for a sponge wave that absorbs `SeqAbsorbSource::PubWord(0..21)`.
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

/// A `V` claim emitted by [`verify_fold_sponge_gkr_circuit`]: either sparse or rank-1 factored
/// (`sum_{(lw, pairs)} lw * sum_{(cell, ep)} ep * V[cell] + sum_{(cell, w)} w * V[cell] == target`).
#[derive(Clone)]
pub(crate) enum SpongeVClaim {
    Sparse(SparseVClaim),
    Factored {
        slot_pt: Vec<CircuitExt2>,
        lane_groups: Vec<(CircuitExt2, Vec<(usize, CircuitExt2)>)>,
        extra: Vec<(usize, CircuitExt2)>,
        target: CircuitExt2,
    },
}

/// Output of [`verify_fold_sponge_gkr_circuit`].
pub(crate) struct FoldSpongeCircuitOutput {
    pub v_claims: Vec<SpongeVClaim>,
    pub g_claims: Vec<SpongeGClaim>,
    pub pub_bindings: Vec<SpongePubWordBinding>,
}

/// Complete in-circuit 3-wave non-chained `Poseidon2-Q64` (`t = 24, rate = 20, cap = 4`)
/// verifier matching `fluxe_batch_statement::fold_sponge::verify_fold_sponge_gkr` bit-for-bit!
///
/// When `pubs_opt` is `Some(pubs)`, computes honest `v_pub_eval` for Wave 2;
/// when `pubs_opt` is `None` (`VerifierShape` mode), uses `0` so the compiled shape is
/// 100% batch-invariant!
pub(crate) fn verify_fold_sponge_gkr_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    proof_bytes: &[u8],
    sched: &FoldSpongeSchedule,
    pubs_opt: Option<&[PublicInputs]>,
    log_n: usize,
) -> FoldSpongeCircuitOutput {
    let one_c = CircuitExt2::one(tb);
    let zero_c = CircuitExt2::zero(tb);

    let r_p_top = ks.challenge_ext2(tb, P2_SEQ_CKPT_VARS);
    let r_slot_top = ks.challenge_ext2(tb, log_n);
    let alpha_ckpt = ks.challenge_ext2(tb, 1)[0];
    let r_slot_sq = ks.challenge_ext2(tb, log_n);
    let gamma_sq = ks.challenge_ext2(tb, 1)[0];

    let mut v_claims: Vec<SpongeVClaim> = Vec::with_capacity(5);
    let mut g_claims: Vec<SpongeGClaim> = Vec::with_capacity(2);
    let mut pub_bindings: Vec<SpongePubWordBinding> = Vec::with_capacity(1);

    // =========================================================================
    // Wave 2: Sequential Transcript (128 * N, 80 active perms)
    // =========================================================================
    let mut chain_lane_w = [one_c; POSEIDON2_WIDTH];
    for l in 1..POSEIDON2_WIDTH {
        chain_lane_w[l] = CircuitExt2::mul(tb, chain_lane_w[l - 1], alpha_ckpt);
    }

    // 2a. `S_ckpt[slot, 0] == sched.init_state`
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
        v_claims.push(SpongeVClaim::Sparse(SparseVClaim {
            slot_pt: r_slot_top.clone(),
            entries,
            target: init_target,
        }));
    }

    // 2b. Chaining `Y_2[p] == S_ckpt[p + 1]` for `p in 0..seq_total_perms - 1`
    // Factored by lane (`24` lanes × `79` perms) so `SC_V` avoids pre-multiplying `eq_p_top[p] * chain_lane_w[l]`.
    let eq_p_top = build_eq_table_circuit(tb, &r_p_top);
    let seq_chain_active = sched.seq_total_perms - 1;
    let chain_claim = {
        let lane_groups: Vec<(CircuitExt2, Vec<(usize, CircuitExt2)>)> = (0..POSEIDON2_WIDTH)
            .map(|l| {
                let pairs = (0..seq_chain_active)
                    .map(|p| (V_OFF_P2_CKPT + (p + 1) * POSEIDON2_WIDTH + l, eq_p_top[p]))
                    .collect();
                (chain_lane_w[l], pairs)
            })
            .collect();
        let msg = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
        v_claims.push(SpongeVClaim::Factored {
            slot_pt: r_slot_top.clone(),
            lane_groups,
            extra: Vec::new(),
            target: msg,
        });
        msg
    };

    // 2c. Sequential squeezes (`VCell`, `RhoLimb(0..36)`, `SeedCLimb(0..4)`)
    let mut sq_top_entries: Vec<(usize, usize, CircuitExt2)> =
        Vec::with_capacity(sched.seq_squeezes.len());
    let mut sq_v_entries: Vec<(usize, CircuitExt2)> = Vec::new();
    let mut rho_limb_weights = [zero_c; RHO_LIMB_COUNT];
    let mut seed_c_limb_weights = [zero_c; 4];

    let mut pow = gamma_sq;
    for (idx, ev) in sched.seq_squeezes.iter().enumerate() {
        sq_top_entries.push((ev.perm_idx, ev.lane, pow));
        match ev.target {
            SqueezeTarget::VCell(cell) => {
                sq_v_entries.push((cell, pow));
            }
            SqueezeTarget::RhoLimb(m) => {
                rho_limb_weights[m] = CircuitExt2::add(tb, rho_limb_weights[m], pow);
            }
            SqueezeTarget::SeedCLimb(w) => {
                seed_c_limb_weights[w] = CircuitExt2::add(tb, seed_c_limb_weights[w], pow);
            }
        }
        if idx + 1 < sched.seq_squeezes.len() {
            pow = CircuitExt2::mul(tb, pow, gamma_sq);
        }
    }

    let sq_msg = ks.receive_ext2_group(tb, proof_bytes, 2);
    v_claims.push(SpongeVClaim::Sparse(SparseVClaim {
        slot_pt: r_slot_sq.clone(),
        entries: sq_v_entries,
        target: sq_msg[0],
    }));
    g_claims.push(SpongeGClaim::SeqSqueeze {
        slot_pt: r_slot_sq.clone(),
        rho_limb_weights,
        seed_c_limb_weights,
        target: sq_msg[1],
    });

    let out_claim_2 = {
        let s = CircuitExt2::add(tb, chain_claim, sq_msg[0]);
        CircuitExt2::add(tb, s, sq_msg[1])
    };

    let res_2 = verify_poseidon2_gkr_weighted_circuit(
        tb,
        ks,
        proof_bytes,
        P2_SEQ_CKPT_VARS + log_n,
        out_claim_2,
        |tb, pt_lsb| {
            let (pt_p, pt_slot) = pt_lsb.split_at(P2_SEQ_CKPT_VARS);
            let eq_pt_p = build_eq_table_circuit(tb, pt_p);
            let mut p_ch_dot = zero_c;
            for p in 0..seq_chain_active {
                let t = CircuitExt2::mul(tb, eq_pt_p[p], eq_p_top[p]);
                p_ch_dot = CircuitExt2::add(tb, p_ch_dot, t);
            }
            let mut sq_dot = [zero_c; POSEIDON2_WIDTH];
            for &(p, l, w) in &sq_top_entries {
                let t = CircuitExt2::mul(tb, eq_pt_p[p], w);
                sq_dot[l] = CircuitExt2::add(tb, sq_dot[l], t);
            }
            let es_ch_raw = eval_eq_circuit(tb, &r_slot_top, pt_slot);
            let es_ch = CircuitExt2::mul(tb, es_ch_raw, p_ch_dot);
            let es_sq = eval_eq_circuit(tb, &r_slot_sq, pt_slot);
            std::array::from_fn(|l| {
                let t0 = CircuitExt2::mul(tb, es_ch, chain_lane_w[l]);
                let t1 = CircuitExt2::mul(tb, es_sq, sq_dot[l]);
                CircuitExt2::add(tb, t0, t1)
            })
        },
    );

    let (r_p2, r_slot_2) = res_2.input_point_lsb.split_at(P2_SEQ_CKPT_VARS);
    let eq_p2 = build_eq_table_circuit(tb, r_p2);

    // Build factored Wave-2 `V` entries (`V_OFF_P2_CKPT` for all `128` ckpts + `SeqAbsorbSource::VCell`),
    // computing `eq_p2[p] * input_lane_weights[l]` lazily ONLY for `seq_absorbs` events!
    let mut v2_lane_groups: Vec<(CircuitExt2, Vec<(usize, CircuitExt2)>)> = (0..POSEIDON2_WIDTH)
        .map(|l| {
            let pairs = (0..P2_SEQ_CKPTS)
                .map(|p| (V_OFF_P2_CKPT + p * POSEIDON2_WIDTH + l, eq_p2[p]))
                .collect();
            (res_2.input_lane_weights[l], pairs)
        })
        .collect();
    let mut ckpt_coeff_cache: std::collections::BTreeMap<(usize, usize), CircuitExt2> =
        std::collections::BTreeMap::new();

    let mut w_l1_local = [[zero_c; POSEIDON2_CAP]; P2_L1_PERMS];
    let mut has_w_l1 = [[false; POSEIDON2_CAP]; P2_L1_PERMS];
    let mut d2_const_fixed = zero_c;
    let mut pub_word_weights = [zero_c; 21];

    for ev in &sched.seq_absorbs {
        match ev.source {
            SeqAbsorbSource::VCell(cell) => {
                v2_lane_groups[ev.lane].1.push((cell, eq_p2[ev.perm_idx]));
            }
            SeqAbsorbSource::Const(fp) => {
                let v_u64 = fp.to_canonical_u64();
                if v_u64 != 0 {
                    let coeff = *ckpt_coeff_cache
                        .entry((ev.perm_idx, ev.lane))
                        .or_insert_with(|| {
                            CircuitExt2::mul(tb, eq_p2[ev.perm_idx], res_2.input_lane_weights[ev.lane])
                        });
                    let cw = tb.pub_const(F128::new(v_u64, 0));
                    let t = CircuitExt2::mul_scalar(tb, coeff, cw);
                    d2_const_fixed = CircuitExt2::add(tb, d2_const_fixed, t);
                }
            }
            SeqAbsorbSource::PubWord(w) => {
                let coeff = *ckpt_coeff_cache
                    .entry((ev.perm_idx, ev.lane))
                    .or_insert_with(|| {
                        CircuitExt2::mul(tb, eq_p2[ev.perm_idx], res_2.input_lane_weights[ev.lane])
                    });
                pub_word_weights[w] = CircuitExt2::add(tb, pub_word_weights[w], coeff);
            }
            SeqAbsorbSource::L1Digest(l1_idx, cap_lane) => {
                let coeff = *ckpt_coeff_cache
                    .entry((ev.perm_idx, ev.lane))
                    .or_insert_with(|| {
                        CircuitExt2::mul(tb, eq_p2[ev.perm_idx], res_2.input_lane_weights[ev.lane])
                    });
                w_l1_local[l1_idx][cap_lane] =
                    CircuitExt2::add(tb, w_l1_local[l1_idx][cap_lane], coeff);
                has_w_l1[l1_idx][cap_lane] = true;
            }
        }
    }

    // Expose single batch-invariant `SpongePubWordBinding` (wave 2)
    let d2_pub_const = {
        let r_slot_pub: Vec<Fp64Ext2> = r_slot_2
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
                let active_w: Vec<(usize, FluxeExtField)> = (0..21)
                    .filter_map(|w| {
                        if ww_jolt[w] != FluxeExtField::zero() {
                            Some((w, ww_jolt[w]))
                        } else {
                            None
                        }
                    })
                    .collect();
                let acc = if pubs.len() >= 1024 {
                    use rayon::prelude::{
                        IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator,
                    };
                    pubs.par_iter()
                        .enumerate()
                        .map(|(slot, pub_i)| {
                            let words = FoldSpongeSchedule::pub_words(pub_i);
                            let mut local = FluxeExtField::zero();
                            for &(w, ww) in &active_w {
                                local += ww * FluxeExtField::new(words[w], FluxeBaseField::zero());
                            }
                            eq_s[slot] * local
                        })
                        .reduce(FluxeExtField::zero, |a, b| a + b)
                } else {
                    let mut acc = FluxeExtField::zero();
                    for (slot, pub_i) in pubs.iter().enumerate() {
                        let words = FoldSpongeSchedule::pub_words(pub_i);
                        let mut local = FluxeExtField::zero();
                        for &(w, ww) in &active_w {
                            local += ww * FluxeExtField::new(words[w], FluxeBaseField::zero());
                        }
                        acc += eq_s[slot] * local;
                    }
                    acc
                };
                Fp64Ext2::new(acc.c0().to_canonical_u64(), acc.c1().to_canonical_u64())
            } else {
                Fp64Ext2::ZERO
            };
        let v_pub_c = alloc_public_ext2(tb, v_pub_val);
        pub_bindings.push(SpongePubWordBinding {
            wave: 2,
            r_slot: r_slot_pub,
            word_weights: ww_pub,
            v_pub_eval: v_pub_val,
        });
        CircuitExt2::add(tb, d2_const_fixed, v_pub_c)
    };

    let claim_l1 = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
    let v2_claim = {
        let s = CircuitExt2::add(tb, d2_pub_const, claim_l1);
        CircuitExt2::sub(tb, res_2.input_claim, s)
    };
    v_claims.push(SpongeVClaim::Factored {
        slot_pt: r_slot_2.to_vec(),
        lane_groups: v2_lane_groups,
        extra: Vec::new(),
        target: v2_claim,
    });

    // =========================================================================
    // Wave 1: L1 Internal Tree (128 * N, 100 active perms)
    // =========================================================================
    let res_1 = verify_poseidon2_gkr_weighted_circuit(
        tb,
        ks,
        proof_bytes,
        P2_L1_VARS + log_n,
        claim_l1,
        |tb, pt_lsb| {
            let (pt_p1, pt_slot) = pt_lsb.split_at(P2_L1_VARS);
            let eq_pt_p1 = build_eq_table_circuit(tb, pt_p1);
            let es = eval_eq_circuit(tb, r_slot_2, pt_slot);
            let mut cap_acc = [zero_c; POSEIDON2_CAP];
            for p in 0..sched.l1_perms.len() {
                let ep = eq_pt_p1[p];
                for c in 0..POSEIDON2_CAP {
                    if has_w_l1[p][c] {
                        let t = CircuitExt2::mul(tb, ep, w_l1_local[p][c]);
                        cap_acc[c] = CircuitExt2::add(tb, cap_acc[c], t);
                    }
                }
            }
            let mut out = [zero_c; POSEIDON2_WIDTH];
            for c in 0..POSEIDON2_CAP {
                out[c] = CircuitExt2::mul(tb, es, cap_acc[c]);
            }
            out
        },
    );

    let (r_p1, r_slot_1) = res_1.input_point_lsb.split_at(P2_L1_VARS);
    let eq_p1 = build_eq_table_circuit(tb, r_p1);

    let mut w_l0_local = [[zero_c; POSEIDON2_CAP]; P2_L0_PERMS];
    let mut has_w_l0 = [[false; POSEIDON2_CAP]; P2_L0_PERMS];
    let mut cap_sum_1 = [zero_c; POSEIDON2_CAP];

    for (p, spec) in sched.l1_perms.iter().enumerate() {
        let ep = eq_p1[p];
        for lane in 0..POSEIDON2_RATE {
            if let Some((l0_idx, cap_lane)) = spec.rate_inputs[lane] {
                let coeff = CircuitExt2::mul(tb, ep, res_1.input_lane_weights[lane]);
                w_l0_local[l0_idx][cap_lane] =
                    CircuitExt2::add(tb, w_l0_local[l0_idx][cap_lane], coeff);
                has_w_l0[l0_idx][cap_lane] = true;
            }
        }
        for c in 0..POSEIDON2_CAP {
            let v_u64 = spec.cap_consts[c].to_canonical_u64();
            if v_u64 != 0 {
                let cw = tb.pub_const(F128::new(v_u64, 0));
                let t = CircuitExt2::mul_scalar(tb, ep, cw);
                cap_sum_1[c] = CircuitExt2::add(tb, cap_sum_1[c], t);
            }
        }
    }
    let mut cap_const_1 = zero_c;
    for c in 0..POSEIDON2_CAP {
        let t = CircuitExt2::mul(tb, cap_sum_1[c], res_1.input_lane_weights[POSEIDON2_RATE + c]);
        cap_const_1 = CircuitExt2::add(tb, cap_const_1, t);
    }
    let claim_l0 = CircuitExt2::sub(tb, res_1.input_claim, cap_const_1);

    // =========================================================================
    // Wave 0: L0 Leaf Tree (512 * N, 489 active perms)
    // =========================================================================
    let res_0 = verify_poseidon2_gkr_weighted_circuit(
        tb,
        ks,
        proof_bytes,
        P2_L0_VARS + log_n,
        claim_l0,
        |tb, pt_lsb| {
            let (pt_p0, pt_slot) = pt_lsb.split_at(P2_L0_VARS);
            let eq_pt_p0 = build_eq_table_circuit(tb, pt_p0);
            let es = eval_eq_circuit(tb, r_slot_1, pt_slot);
            let mut cap_acc = [zero_c; POSEIDON2_CAP];
            for p in 0..sched.l0_perms.len() {
                let ep = eq_pt_p0[p];
                for c in 0..POSEIDON2_CAP {
                    if has_w_l0[p][c] {
                        let t = CircuitExt2::mul(tb, ep, w_l0_local[p][c]);
                        cap_acc[c] = CircuitExt2::add(tb, cap_acc[c], t);
                    }
                }
            }
            let mut out = [zero_c; POSEIDON2_WIDTH];
            for c in 0..POSEIDON2_CAP {
                out[c] = CircuitExt2::mul(tb, es, cap_acc[c]);
            }
            out
        },
    );

    let (r_p0, r_slot_0) = res_0.input_point_lsb.split_at(P2_L0_VARS);
    let eq_p0 = build_eq_table_circuit(tb, r_p0);

    let inv256_u64 = fp64_pow_nat(256, FP64_MODULUS - 2);
    let inv256_w = tb.pub_const(F128::new(inv256_u64, 0));
    let offset_u0_inv256_u64 = crate::tables::fp64_mul(RANGE_U0_I.neg_bound as u64, inv256_u64);
    let offset_u0_inv256_w = tb.pub_const(F128::new(offset_u0_inv256_u64, 0));

    let mut v0_lane_groups: Vec<(CircuitExt2, Vec<(usize, CircuitExt2)>)> = (0..POSEIDON2_RATE)
        .map(|lane| {
            (
                res_0.input_lane_weights[lane],
                Vec::with_capacity(sched.l0_perms.len()),
            )
        })
        .collect();
    let mut v0_u1_extra: Vec<(usize, CircuitExt2)> = Vec::with_capacity(512);
    let mut g0_u1_entries: Vec<(usize, CircuitExt2)> = Vec::with_capacity(512);
    let mut u1_coeff_sum = zero_c;
    let mut cap_sum_0 = [zero_c; POSEIDON2_CAP];

    for (p, spec) in sched.l0_perms.iter().enumerate() {
        let ep = eq_p0[p];
        for lane in 0..POSEIDON2_RATE {
            match spec.rate_inputs[lane] {
                L0Source::Zero => {}
                L0Source::VCell(cell) => {
                    v0_lane_groups[lane].1.push((cell, ep));
                }
                L0Source::U1Derived(idx) => {
                    let coeff = CircuitExt2::mul(tb, ep, res_0.input_lane_weights[lane]);
                    let c_inv = CircuitExt2::mul_scalar(tb, coeff, inv256_w);
                    v0_u1_extra.push((V_OFF_U_DERIVED + idx, c_inv));
                    u1_coeff_sum = CircuitExt2::add(tb, u1_coeff_sum, coeff);
                    g0_u1_entries.push((idx, coeff));
                }
            }
        }
        for c in 0..POSEIDON2_CAP {
            let v_u64 = spec.cap_consts[c].to_canonical_u64();
            if v_u64 != 0 {
                let cw = tb.pub_const(F128::new(v_u64, 0));
                let t = CircuitExt2::mul_scalar(tb, ep, cw);
                cap_sum_0[c] = CircuitExt2::add(tb, cap_sum_0[c], t);
            }
        }
    }

    let mut const_0 = CircuitExt2::mul_scalar(tb, u1_coeff_sum, offset_u0_inv256_w);
    for c in 0..POSEIDON2_CAP {
        let t = CircuitExt2::mul(tb, cap_sum_0[c], res_0.input_lane_weights[POSEIDON2_RATE + c]);
        const_0 = CircuitExt2::add(tb, const_0, t);
    }

    let g0_val = ks.receive_ext2_group(tb, proof_bytes, 1)[0];
    let v0_val = {
        let s = CircuitExt2::add(tb, const_0, g0_val);
        CircuitExt2::sub(tb, res_0.input_claim, s)
    };
    v_claims.push(SpongeVClaim::Factored {
        slot_pt: r_slot_0.to_vec(),
        lane_groups: v0_lane_groups,
        extra: v0_u1_extra,
        target: v0_val,
    });
    g_claims.push(SpongeGClaim::U1Derived {
        slot_pt: r_slot_0.to_vec(),
        entries: g0_u1_entries,
        target: g0_val,
    });

    FoldSpongeCircuitOutput {
        v_claims,
        g_claims,
        pub_bindings,
    }
}
