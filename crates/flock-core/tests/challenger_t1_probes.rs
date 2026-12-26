//! Challenger Tier-1 empirical probes:
//! - Odd `num_lanes` (1, 3, 45) & non-multiple-of-64/8/4 `live_words` in PCS (`open_batch_merged` / `verify_batch_merged`) and sparse ZC.
//! - `eval_positions_from_lane_major` edge `unique_qs` (empty, single, `d8 = 256` vs `d8 = 257`, multiple `b0`, `log_inv_rate = 0..=3`) vs reference forward NTT.
//! - `ScratchSlab` sequential reuse & concurrent Rayon allocations.


#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::collections::HashSet;

use flock_core::{
    challenger::FsChallenger,
    field::{F128, F256},
    ntt::AdditiveNttF128,
    pcs::{
        DirectEqInd, OpeningGrinding, PackedDirectClaim, PackedDirectClaimRef, PcsParams,
        commit_lane_major_streaming,
        ligerito::{LigeritoProfile, ProverConfig, VerifierConfig, udr_queries},
        open_batch_merged, verify_batch_merged,
    },
    scratch::{
        enter_slab_scope, slab_committed_bytes, slab_take, slab_take_f128, slab_take_zeroed,
        slab_take_zeroed_f128, slab_used_bytes,
    },
    test_rng::Rng,
    zerocheck::{
        PaddingRun, PaddingSpec, ZerocheckGrinding,
        prove_packed_padded_capture_s_hat_v_c_with_grinding, verify_with_grinding,
    },
};
use rayon::prelude::*;

fn build_eq_table(point: &[F128]) -> Vec<F128> {
    let mut eq = vec![F128::ONE];
    for &r in point {
        let one_minus = F128::ONE + r;
        let half = eq.len();
        let mut next = vec![F128::ZERO; half * 2];
        for (i, &v) in eq.iter().enumerate() {
            next[i] = v * one_minus;
            next[i + half] = v * r;
        }
        eq = next;
    }
    eq
}

fn reference_eval_positions(
    ntt: &AdditiveNttF128,
    q: &[F128],
    num_lanes: usize,
    live: usize,
    d: usize,
    log_inv_rate: usize,
    queries: &[usize],
) -> Vec<Vec<F128>> {
    if queries.is_empty() {
        return Vec::new();
    }
    if live == 0 {
        return vec![vec![F128::ZERO; num_lanes]; queries.len()];
    }
    let n_positions = d << log_inv_rate;
    let mut data = vec![F128::ZERO; n_positions * num_lanes];
    if log_inv_rate == 0 {
        for lane in 0..live {
            for row in 0..d {
                data[row * num_lanes + lane] = q[lane * d + row];
            }
        }
        ntt.forward_transform_interleaved_live_from_layer(&mut data, num_lanes, live, 0);
    } else {
        let mut q_padded = vec![F128::ZERO; num_lanes * d];
        q_padded[..live * d].copy_from_slice(&q[..live * d]);
        ntt.forward_transform_interleaved_from_lane_major_with(
            &mut data,
            &q_padded,
            num_lanes,
            live,
            d,
            None,
        );
    }
    queries
        .iter()
        .map(|&pos| data[pos * num_lanes..(pos + 1) * num_lanes].to_vec())
        .collect()
}

#[test]
fn eval_positions_from_lane_major_edge_queries_and_reference_parity() {
    let mut rng = Rng::new(0x7104_a11e_cafe_0001);

    // 1. Cross-product of small/medium c0, log_inv_rate = 0..=3, odd num_lanes & live <= num_lanes.
    for log_inv_rate in 0..=3usize {
        for c0 in [2usize, 3, 4, 8, 12] {
            let d = 1usize << c0;
            let n_positions = d << log_inv_rate;
            let ntt = AdditiveNttF128::standard(c0 + log_inv_rate);
            for (num_lanes, live) in [(1usize, 1usize), (3, 1), (3, 3), (45, 5), (45, 45), (5, 0)]
            {
                let q: Vec<F128> = (0..live * d).map(|_| rng.f128()).collect();

                // Empty queries.
                assert!(
                    ntt.eval_positions_from_lane_major(
                        &q,
                        num_lanes,
                        live,
                        d,
                        log_inv_rate,
                        &[],
                    )
                    .is_empty()
                );

                // Single query at 0 and at n_positions - 1.
                for single in [0usize, n_positions - 1] {
                    let got = ntt.eval_positions_from_lane_major(
                        &q,
                        num_lanes,
                        live,
                        d,
                        log_inv_rate,
                        &[single],
                    );
                    let want =
                        reference_eval_positions(&ntt, &q, num_lanes, live, d, log_inv_rate, &[single]);
                    assert_eq!(
                        got, want,
                        "single={single} c0={c0} r={log_inv_rate} num_lanes={num_lanes} live={live}"
                    );
                }

                // Multi-b0, unsorted, duplicate queries.
                let mut qs = vec![
                    n_positions - 1,
                    0,
                    d - 1,
                    0,
                    n_positions / 2,
                    (n_positions * 3) / 4,
                    7.min(n_positions - 1),
                    n_positions - 1,
                ];
                if log_inv_rate > 0 {
                    for b0 in 0..(1usize << log_inv_rate) {
                        qs.push(b0 * d + (b0 * 13) % d);
                    }
                }
                let got = ntt.eval_positions_from_lane_major(
                    &q,
                    num_lanes,
                    live,
                    d,
                    log_inv_rate,
                    &qs,
                );
                let want =
                    reference_eval_positions(&ntt, &q, num_lanes, live, d, log_inv_rate, &qs);
                assert_eq!(
                    got, want,
                    "multi c0={c0} r={log_inv_rate} num_lanes={num_lanes} live={live}"
                );
            }
        }
    }

    // 2. Boundary around `num_active_d8 <= 256` vs `> 256` at `c0 = 16, log_inv_rate = 3`
    // (`eval_positions_pruned_top12` vs `eval_positions_pruned_top8`).
    let c0 = 16usize;
    let log_inv_rate = 3usize;
    let d = 1usize << c0;
    let d8 = d >> 8; // 256
    let ntt = AdditiveNttF128::standard(c0 + log_inv_rate);
    for (num_lanes, live) in [(3usize, 3usize), (5, 3)] {
        let q: Vec<F128> = (0..live * d).map(|_| rng.f128()).collect();
        for active_d8 in [256usize, 257] {
            // Spread active d8 blocks across multiple b0 replicas (`reps = 8`, 256 d8 blocks per b0).
            let mut qs = Vec::with_capacity(active_d8 + 4);
            for blk in 0..active_d8 {
                let g_d8 = blk * 7; // crosses b0=0..7
                qs.push(g_d8 * d8 + (blk * 17) % d8);
            }
            // Add unsorted duplicate inside an already active block.
            qs.push(qs[0]);
            qs.reverse();
            let got = ntt.eval_positions_from_lane_major(
                &q,
                num_lanes,
                live,
                d,
                log_inv_rate,
                &qs,
            );
            let want =
                reference_eval_positions(&ntt, &q, num_lanes, live, d, log_inv_rate, &qs);
            assert_eq!(
                got, want,
                "d8 boundary active_d8={active_d8} num_lanes={num_lanes} live={live}"
            );
        }
    }
}

#[test]
fn odd_num_lanes_and_unaligned_live_words_pcs_roundtrip() {
    let mut rng = Rng::new(0x7101_0001_beef_1234);
    let m = 18usize; // dense_log = 18 - 7 = 11 (2048 words)
    let dense_log = m - 7;
    let log_batch_size = 6usize;
    let log_inv_rate = 1usize;
    let c0 = dense_log - log_batch_size; // 5
    let d = 1usize << c0; // 32
    let n_log = 4usize;
    let col_words = 1usize << n_log; // 16
    let k_cols = 1usize << (dense_log - n_log); // 128

    // Test odd num_lanes in {1, 3, 5, 45} with non-rectangular jagged heights whose
    // total `area` (live_words) is odd / not a multiple of 64, 8, or 4.
    for (num_lanes, target_area) in [
        (1usize, 17usize),        // live_words=17 (not % 64, % 8, % 4)
        (3usize, 2 * d + 13),     // live_words=77 (odd, in 3rd lane)
        (5usize, 4 * d + 7),      // live_words=135 (odd, in 5th lane)
        (45usize, 44 * d + 21),   // live_words=1429 (odd, in 45th lane)
    ] {
        assert!(target_area <= num_lanes * d);
        assert!(target_area > (num_lanes - 1) * d);
        assert!(!target_area.is_multiple_of(4));

        // Build non-rectangular heights summing to `target_area`.
        let mut heights = vec![0u64; k_cols];
        let full_cols = target_area / col_words;
        for h in heights.iter_mut().take(full_cols) {
            *h = col_words as u64;
        }
        let rem = target_area % col_words;
        assert!(rem > 0);
        // Split `rem` across two columns so `rectangular_prefix_columns` returns None
        // (forces `merged_sumcheck_rounds_virtual` + `MergedWeightStream`).
        if rem > 1 {
            heights[full_cols] = (rem - 1) as u64;
            heights[full_cols + 1] = 1;
        } else {
            heights[full_cols - 1] = (col_words - 1) as u64;
            heights[full_cols] = 2;
        }
        let area: u64 = heights.iter().sum();
        assert_eq!(area as usize, target_area);

        let params = PcsParams {
            m,
            log_inv_rate,
            log_batch_size,
            profile: LigeritoProfile::FastAffine,
            num_lanes: Some(num_lanes),
            merkle_hash: Default::default(),
        };
        let lig_p = ProverConfig {
            log_inv_rates: vec![log_inv_rate, log_inv_rate + 2],
            recursive_steps: 1,
            initial_log_msg_cols: c0,
            initial_log_num_interleaved: log_batch_size,
            initial_k: log_batch_size,
            recursive_log_msg_cols: vec![c0 - 2],
            recursive_ks: vec![2],
            queries: vec![udr_queries(log_inv_rate), udr_queries(log_inv_rate + 2)],
            grinding_bits: vec![0, 0],
            fold_grinding_bits: vec![0, 0],
            claim_batch_grinding_bits: vec![0, 0],
            consistency_batch_grinding_bits: vec![0, 0],
            ood_samples: vec![1, 1],
            merkle_hash: params.merkle_hash,
            stratified: vec![],
        }
        .with_default_stratified();
        let lig_v = VerifierConfig {
            log_inv_rates: lig_p.log_inv_rates.clone(),
            recursive_steps: lig_p.recursive_steps,
            initial_log_msg_cols: lig_p.initial_log_msg_cols,
            initial_log_num_interleaved: lig_p.initial_log_num_interleaved,
            initial_k: lig_p.initial_k,
            recursive_log_msg_cols: lig_p.recursive_log_msg_cols.clone(),
            recursive_ks: lig_p.recursive_ks.clone(),
            queries: lig_p.queries.clone(),
            grinding_bits: lig_p.grinding_bits.clone(),
            fold_grinding_bits: lig_p.fold_grinding_bits.clone(),
            claim_batch_grinding_bits: lig_p.claim_batch_grinding_bits.clone(),
            consistency_batch_grinding_bits: lig_p.consistency_batch_grinding_bits.clone(),
            ood_samples: lig_p.ood_samples.clone(),
            merkle_hash: lig_p.merkle_hash,
            stratified: lig_p.stratified.clone(),
        };

        // Allocate `q` to exact live-lane length `num_lanes * d`, populated only up to `target_area`.
        let mut q = vec![F128::ZERO; num_lanes * d];
        for w in q[..target_area].iter_mut() {
            *w = rng.f128();
        }
        let (commitment, prover_data) = commit_lane_major_streaming(&q, &params);

        let full_pt: Vec<F128> = (0..dense_log).map(|_| rng.f128()).collect();
        let eq_row = build_eq_table(&full_pt[..n_log]);
        let eq_col = build_eq_table(&full_pt[n_log..]);
        let mut val = F128::ZERO;
        let mut off = 0usize;
        for (y, &h) in heights.iter().enumerate() {
            let ec = eq_col[y];
            for r in 0..(h as usize) {
                val += q[off + r] * eq_row[r] * ec;
            }
            off += h as usize;
        }
        assert_eq!(off, target_area);
        let pd_claim = PackedDirectClaim {
            point: full_pt.clone(),
            value: val,
            eq_ind: DirectEqInd::EqPoint(full_pt.clone()),
        };
        let pd_claim_ref = PackedDirectClaimRef {
            point: &full_pt,
            value: val,
        };

        let mut ch_p = FsChallenger::new(b"challenger-t1-odd-lanes");
        let pf = open_batch_merged(
            q,
            None,
            &prover_data,
            &commitment,
            &[],
            &[],
            &[],
            &[pd_claim],
            &PaddingSpec::dense(m),
            &heights,
            n_log,
            &lig_p,
            OpeningGrinding::disabled(),
            &mut ch_p,
        );

        let mut ch_v = FsChallenger::new(b"challenger-t1-odd-lanes");
        verify_batch_merged(
            &commitment,
            &[],
            &[],
            &[],
            &[pd_claim_ref],
            &heights,
            n_log,
            &pf,
            &lig_v,
            OpeningGrinding::disabled(),
            &mut ch_v,
        )
        .expect("odd num_lanes + unaligned area must verify");

        // Tampered claim value must fail verification.
        let bad_claim_ref = PackedDirectClaimRef {
            point: &full_pt,
            value: val + F128::ONE,
        };
        let mut ch_bad = FsChallenger::new(b"challenger-t1-odd-lanes");
        assert!(
            verify_batch_merged(
                &commitment,
                &[],
                &[],
                &[],
                &[bad_claim_ref],
                &heights,
                n_log,
                &pf,
                &lig_v,
                OpeningGrinding::disabled(),
                &mut ch_bad,
            )
            .is_err(),
            "tampered claim must reject"
        );
    }
}

#[test]
fn sparse_zerocheck_8to1_unaligned_live_words_matches_dense() {
    let mut rng = Rng::new(0x7103_8811_dead_beef);
    let m = 17usize; // n_mlv = 17 - 7 = 10 >= 6 -> exercises 8->1 fold3_packed_round456_sparse
    let n_bytes = (1usize << m) / 8;

    // Live words not a multiple of 64, 8, or 4: 65 blocks * 1 word = 65 words,
    // and 129 blocks * 2 words = 258 words, with a trailing zero gap.
    for (k_log, useful_bits, n_blocks) in [(7usize, 96usize, 65usize), (8, 200, 129)] {
        let total_bits = n_blocks << k_log;
        let run_words = total_bits / 128;
        assert!(total_bits < (1usize << m));
        assert!(!run_words.is_multiple_of(4));

        let spec = PaddingSpec::from_runs(vec![PaddingRun {
            k_log,
            useful_bits_per_block: useful_bits,
            n_blocks,
        }]);
        let dense_spec = PaddingSpec::dense(m);

        let mut a = vec![0u8; n_bytes];
        let mut b = vec![0u8; n_bytes];
        for (lo, hi) in spec.useful_intervals() {
            for bit in lo..hi {
                let r = rng.next_u64();
                a[bit / 8] |= ((r & 1) as u8) << (bit % 8);
                b[bit / 8] |= (((r >> 1) & 1) as u8) << (bit % 8);
            }
        }
        let c: Vec<u8> = a.iter().zip(&b).map(|(x, y)| x & y).collect();

        let mut ch_s = FsChallenger::new(b"zc-unaligned-8to1");
        let mut ch_d = FsChallenger::new(b"zc-unaligned-8to1");

        let (pf_s, claim_s, _) = prove_packed_padded_capture_s_hat_v_c_with_grinding(
            &a,
            &b,
            &c,
            m,
            &spec,
            ZerocheckGrinding::disabled(),
            &mut ch_s,
        );
        let (pf_d, claim_d, _) = prove_packed_padded_capture_s_hat_v_c_with_grinding(
            &a,
            &b,
            &c,
            m,
            &dense_spec,
            ZerocheckGrinding::disabled(),
            &mut ch_d,
        );
        assert_eq!(pf_s, pf_d, "sparse 8->1 diverged from dense");
        assert_eq!(claim_s, claim_d);

        let mut ch_v = FsChallenger::new(b"zc-unaligned-8to1");
        let v_claim = verify_with_grinding(m, &pf_s, ZerocheckGrinding::disabled(), &mut ch_v)
            .expect("sparse unaligned 8->1 zerocheck must verify");
        assert_eq!(v_claim, claim_s);
    }
}

#[test]
fn scratch_slab_sequential_and_concurrent_rayon_reuse() {
    let _scope = enter_slab_scope();

    // 1. Sequential phase reuse + coalescing + zeroed re-take over previously dirty region.
    {
        let mut a = slab_take_f128(4096);
        let mut b = slab_take_zeroed_f128(2048);
        assert!(b.iter().all(|w| w.is_zero()));
        for (i, w) in a.iter_mut().enumerate() {
            *w = F128::new(i as u64 + 1, 0xaaaa_bbbb_cccc_dddd);
        }
        for (i, w) in b.iter_mut().enumerate() {
            *w = F128::new(0xdead_beef, i as u64 + 7);
        }
        let a_ptr = a.as_ptr() as usize;
        let b_ptr = b.as_ptr() as usize;
        assert!(a_ptr + a.len() * 16 <= b_ptr || b_ptr + b.len() * 16 <= a_ptr);

        // Free `a` (creates a free range at base), keep `b` live.
        drop(a);
        let used_with_b = slab_used_bytes();

        // Allocate `c` <= `a.len()`: must reuse `a`'s free slot without growing `used_top`.
        let mut c = slab_take_zeroed_f128(4096);
        assert!(
            c.iter().all(|w| w.is_zero()),
            "zeroed reuse over dirty slab slot must clear stale bytes"
        );
        assert_eq!(c.as_ptr() as usize, a_ptr);
        assert_eq!(slab_used_bytes(), used_with_b);
        c.fill(F128::new(0x5555, 0x6666));

        drop(b);
        drop(c);

        // Now `slab_take_zeroed::<F256>` over the whole dirty region must be all-zero.
        let d = slab_take_zeroed::<F256>(3072);
        assert!(d.iter().all(|w| *w == F256::ZERO));
        assert!(slab_committed_bytes() > 0);
    }

    // 2. Concurrent Rayon `slab_take` / `slab_take_zeroed` across mixed element types (`F128`, `F256`, `u8`).
    let ranges: Vec<(usize, usize)> = (0..64usize)
        .into_par_iter()
        .map(|tid| {
            let mut f1 = slab_take_zeroed_f128(1024 + tid * 17);
            assert!(f1.iter().all(|w| w.is_zero()));
            let tag = F128::new(tid as u64 + 1, 0x9999);
            f1.fill(tag);

            let mut u = slab_take_zeroed::<u8>(4096 + tid * 31);
            assert!(u.iter().all(|&b| b == 0));
            u.fill((tid & 0xff) as u8 ^ 0x5a);

            let mut f2 = slab_take::<F256>(256 + tid);
            f2.fill(F256::new(tag, tag));

            // Verify no concurrent thread overwrote our slices.
            assert!(f1.iter().all(|&w| w == tag));
            assert!(u.iter().all(|&b| b == ((tid & 0xff) as u8 ^ 0x5a)));
            assert!(f2.iter().all(|&w| w == F256::new(tag, tag)));

            let lo = f1.as_ptr() as usize;
            let hi = lo + f1.len() * std::mem::size_of::<F128>();
            (lo, hi)
        })
        .collect();

    let unique_starts: HashSet<usize> = ranges.iter().map(|&(lo, _)| lo).collect();
    assert!(!unique_starts.is_empty());
}
