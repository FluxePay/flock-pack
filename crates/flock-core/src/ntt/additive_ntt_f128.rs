// Copyright 2024-2025 Irreducible, Inc.
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// The algorithm skeleton (iterative LCH NTT, neighbors-last ordering) is
// derived from binius64's `NeighborsLastReference`
// (https://github.com/binius-zk/binius64, `crates/math/src/ntt/reference.rs`).
// The interleaved SoA layout, fused 2-layer butterfly, and parallelization
// strategy are original to Flock.

//! Additive NTT over F_{2^128} using the LCH novel polynomial basis.
//!
//! Iterative LCH NTT skeleton derived from binius64's `NeighborsLastReference`,
//! with an interleaved SoA layout, a fused 2-layer butterfly, and rayon-based
//! parallelization added on top. The forward transform maps polynomial
//! coefficients (in the novel polynomial basis) to evaluations over an
//! F_2-affine subspace; the inverse reverses this. Used by the PCS commit and
//! by FRI folding.
//!
//! ## Convention
//!
//! Given a basis `{β_0, …, β_{ℓ-1}}` of an F_2-subspace V ⊂ F_{2^128}, define
//! the subspace polynomials W_i recursively:
//! ```text
//!     W_0(z) = z
//!     W_i(z) = W_{i-1}(z) · (W_{i-1}(z) + W_{i-1}(β_{i-1}))     (for i ≥ 1)
//! ```
//! and the *normalized* forms `Ŵ_i(z) = W_i(z) / W_i(β_i)` so that
//! `Ŵ_i(β_i) = 1`. The "twiddle" at layer `l` and block `b` is then
//! `Ŵ_{ℓ-l-1}(z)` evaluated at the `b`-th element of the F_2-span of
//! `{β_{ℓ-l}, β_{ℓ-l+1}, …, β_{ℓ-1}}`.
//!
//! At forward-transform layer `l` (`l = 0, …, log_d − 1`):
//! - There are `2^l` blocks, each of size `2^(log_d − l)`.
//! - Within each block, pairs `(idx0, idx0 | block_size_half)` are
//!   butterflied with the block's twiddle.
//! - **Pairing at layer `l`**: positions differ by `block_size_half =
//!   2^(log_d − l − 1)`. So at layer 0 pairs are far (N/2 apart), and at the
//!   deepest layer pairs are adjacent (1 apart) — this is "neighbors-last."
//!
//! FRI fold processes layers in **reverse** (deepest first), at which level
//! pairs are adjacent — matching the standard `fold_pair` formula in DP24.

// The deep-fused all-core path exists only where a carryless multiply does;
// its imports go with it.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq")
))]
use std::env::var_os;

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq")
))]
use rayon::current_num_threads;
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator,
    ParallelSliceMut,
};
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
use rayon::prelude::{IntoParallelRefIterator, ParallelSlice};
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
use {
    crate::ntt::additive_ntt_f128::kernels::{
        butterfly_neon_block, butterfly_neon_block_pair, butterfly_neon_block_pair_chunk,
    },
    core::arch::aarch64::{vgetq_lane_u64, vmull_p64, vreinterpretq_u64_p128},
};

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq")
))]
use crate::all_core_pool;
use crate::{
    field::F128,
    ntt::additive_ntt_f128::kernels::{
        butterfly_fused_2layer, butterfly_fused_3layer_rows_tile, butterfly_fused_4layer_rows,
        butterfly_row_pair,
    },
};
mod kernels;

/// Compute the normalized subspace-polynomial evaluation table.
///
/// Returns `evals` where `evals[i] = [Ŵ_i(β_i), Ŵ_i(β_{i+1}), …, Ŵ_i(β_{ℓ-1})]`.
/// The 0-th element of each row is always `1` (by normalization).
fn generate_evals_from_subspace(basis: &[F128]) -> Vec<Vec<F128>> {
    let l = basis.len();
    let mut evals: Vec<Vec<F128>> = Vec::with_capacity(l);

    // evals[0] = [W_0(β_0), W_0(β_1), …, W_0(β_{ℓ-1})] = basis.
    evals.push(basis.to_vec());

    // evals[i][k] = W_i(β_{i+k}) computed from evals[i-1].
    // evals[i-1] = [W_{i-1}(β_{i-1}), W_{i-1}(β_i), W_{i-1}(β_{i+1}), …]
    // We want W_i(β_{i+k}) = W_{i-1}(β_{i+k}) · (W_{i-1}(β_{i+k}) + W_{i-1}(β_{i-1}))
    //                     = evals[i-1][k+1] · (evals[i-1][k+1] + evals[i-1][0])
    for i in 1..l {
        let mut row = Vec::with_capacity(l - i);
        for k in 1..evals[i - 1].len() {
            let val = evals[i - 1][k] * (evals[i - 1][k] + evals[i - 1][0]);
            row.push(val);
        }
        evals.push(row);
    }

    // Normalize each row by its 0-th element (= W_i(β_i)).
    for row in evals.iter_mut() {
        let inv = row[0].inv();
        for v in row.iter_mut() {
            *v *= inv;
        }
    }

    evals
}

/// Compute `Σ_j bit_j(idx) · basis[j]` — the `idx`-th element of the F_2-span
/// of `basis`.
#[inline]
fn span_get(basis: &[F128], idx: usize) -> F128 {
    let mut acc = F128::ZERO;
    for (j, &b) in basis.iter().enumerate() {
        if (idx >> j) & 1 == 1 {
            acc += b;
        }
    }
    acc
}

/// Additive NTT over F_{2^128} with the standard polynomial-basis subspace.
///
/// The basis is `{1, x, x², …, x^(ℓ-1)}` in F_{2^128} = F_2[x]/(GHASH-poly).
/// This makes the F_2-subspace V = `{0, 1, …, 2^ℓ-1}` (under the natural
/// integer encoding of F_{2^128} elements).
#[derive(Clone, Debug)]
pub struct AdditiveNttF128 {
    /// `evals[i]` of length `ℓ − i`, the normalized subspace polynomial values.
    evals: Vec<Vec<F128>>,
}

struct PrunedLeaf {
    global_block: usize,
    base_pos: usize,
    u_lo: usize,
    u_hi: usize,
}

fn collect_active_leaves(unique_qs: &[usize], sub_d: usize) -> Vec<PrunedLeaf> {
    let mut leaves = Vec::with_capacity(unique_qs.len());
    let mut cursor = 0usize;
    while cursor < unique_qs.len() {
        let g = unique_qs[cursor] / sub_d;
        let end_pos = (g + 1) * sub_d;
        let count = unique_qs[cursor..].partition_point(|&p| p < end_pos);
        debug_assert!(count > 0);
        leaves.push(PrunedLeaf {
            global_block: g,
            base_pos: g * sub_d,
            u_lo: cursor,
            u_hi: cursor + count,
        });
        cursor += count;
    }
    leaves
}

fn count_active_blocks(unique_qs: &[usize], sub_d: usize) -> usize {
    let mut count = 0usize;
    let mut cursor = 0usize;
    while cursor < unique_qs.len() {
        let g = unique_qs[cursor] / sub_d;
        let end_pos = (g + 1) * sub_d;
        cursor += unique_qs[cursor..].partition_point(|&p| p < end_pos);
        count += 1;
    }
    count
}

fn group_leaves_by_b0(
    leaves: &[PrunedLeaf],
    top_steps: usize,
    sub_d: usize,
    max_elems: usize,
) -> Vec<(usize, usize)> {
    let max_group_leaves = (max_elems / sub_d.max(1)).max(1);
    let mut groups = Vec::new();
    let mut start = 0usize;
    while start < leaves.len() {
        let mut end = start;
        loop {
            let b0 = leaves[end].global_block >> top_steps;
            let mut b0_end = end + 1;
            while b0_end < leaves.len() && (leaves[b0_end].global_block >> top_steps) == b0 {
                b0_end += 1;
            }
            if end > start && b0_end - start > max_group_leaves {
                break;
            }
            end = b0_end;
            if end == leaves.len() || end - start >= max_group_leaves {
                break;
            }
        }
        groups.push((start, end));
        start = end;
    }
    groups
}

fn build_pruned_nodes<'a>(
    leaf_buf: &'a mut [F128],
    sub_d: usize,
    batch_cap: usize,
    leaves: &[PrunedLeaf],
    unique_qs: &'a [usize],
    mut rem_rows: &'a mut [F128],
    num_lanes: usize,
) -> Vec<PrunedNode<'a>> {
    let chunk_len = sub_d * batch_cap;
    let base_u = leaves.first().map_or(0, |l| l.u_lo);
    let mut prev_u = base_u;
    let mut init_nodes = Vec::with_capacity(leaves.len());
    for (leaf, sub) in leaves.iter().zip(leaf_buf.chunks_exact_mut(chunk_len)) {
        debug_assert_eq!(leaf.u_lo, prev_u);
        let count = leaf.u_hi - leaf.u_lo;
        let (out_leaf, rest) = rem_rows.split_at_mut(count * num_lanes);
        rem_rows = rest;
        prev_u = leaf.u_hi;
        init_nodes.push(PrunedNode {
            sub,
            base_pos: leaf.base_pos,
            global_block: leaf.global_block,
            qs: &unique_qs[leaf.u_lo..leaf.u_hi],
            out: out_leaf,
        });
    }
    debug_assert!(rem_rows.is_empty());
    init_nodes
}

struct PrunedNode<'a> {
    sub: &'a mut [F128],
    base_pos: usize,
    global_block: usize,
    qs: &'a [usize],
    out: &'a mut [F128],
}

#[allow(clippy::too_many_arguments)]
fn split_pruned_node<'a>(
    sub: &'a mut [F128],
    base_pos: usize,
    global_block: usize,
    block_size: usize,
    batch_cap: usize,
    step: usize,
    qs: &'a [usize],
    out: &'a mut [F128],
    num_lanes: usize,
    dst: &mut Vec<PrunedNode<'a>>,
) {
    let child_count = 1usize << step;
    let child_block = block_size >> step;
    let child_len = child_block * batch_cap;
    let mut rem_qs = qs;
    let mut rem_out = out;
    for (c, child_sub) in sub.chunks_exact_mut(child_len).enumerate().take(child_count) {
        if rem_qs.is_empty() {
            break;
        }
        let child_base = base_pos + c * child_block;
        let child_end = child_base + child_block;
        let count = rem_qs.partition_point(|&p| p < child_end);
        if count == 0 {
            continue;
        }
        let (c_qs, rest_qs) = rem_qs.split_at(count);
        let (c_out, rest_out) = rem_out.split_at_mut(count * num_lanes);
        rem_qs = rest_qs;
        rem_out = rest_out;
        dst.push(PrunedNode {
            sub: child_sub,
            base_pos: child_base,
            global_block: (global_block << step) + c,
            qs: c_qs,
            out: c_out,
        });
    }
    debug_assert!(rem_qs.is_empty());
}

impl AdditiveNttF128 {
    /// Construct an NTT from an explicit F_2-basis.
    pub fn new(basis: &[F128]) -> Self {
        Self {
            evals: generate_evals_from_subspace(basis),
        }
    }

    /// Standard NTT with basis `{1, x, x², …, x^(dim-1)}`. Requires `dim ≤ 64`
    /// (the low 64 bits of F_{2^128} hold these basis vectors).
    pub fn standard(dim: usize) -> Self {
        assert!(dim <= 64, "standard NTT requires dim ≤ 64");
        let basis: Vec<F128> = (0..dim).map(|i| F128::new(1u64 << i, 0)).collect();
        Self::new(&basis)
    }

    pub fn log_domain_size(&self) -> usize {
        self.evals.len()
    }

    /// Twiddle at `(layer, block)` for the forward NTT and FRI fold.
    ///
    /// At layer `l` ∈ `[0, ℓ)`, block index `b` ∈ `[0, 2^l)`:
    /// `twiddle(l, b) = Σ_j bit_j(b) · Ŵ_{ℓ-l-1}(β_{ℓ-l+j})`
    ///
    /// (The 0-th element of the row corresponds to `Ŵ_{ℓ-l-1}(β_{ℓ-l-1}) = 1`,
    /// which is "absorbed" into the butterfly and not in the twiddle.)
    pub fn twiddle(&self, layer: usize, block: usize) -> F128 {
        let v = &self.evals[self.log_domain_size() - layer - 1];
        span_get(&v[1..], block)
    }

    /// Derive the 3 twiddles `(t0, t1_a, t1_b)` for a fused 2-layer block at
    /// `(layer, block)` using O(1) XORs for the inner layer.
    #[inline]
    fn twiddles_2layer(&self, layer: usize, block: usize) -> (F128, F128, F128) {
        let log_dom = self.log_domain_size();
        let t0 = span_get(&self.evals[log_dom - layer - 1][1..], block);
        let v1 = &self.evals[log_dom - layer - 2];
        let b1 = span_get(&v1[1..], block << 1);
        (t0, b1, b1 + v1[1])
    }

    /// Derive the 7 twiddles `(t0, t1[2], t2[4])` for a fused 3-layer block at
    /// `(layer, block)` using O(1) XORs for the inner layers.
    #[inline]
    fn twiddles_3layer(&self, layer: usize, block: usize) -> (F128, [F128; 2], [F128; 4]) {
        let log_dom = self.log_domain_size();
        let t0 = span_get(&self.evals[log_dom - layer - 1][1..], block);
        let v1 = &self.evals[log_dom - layer - 2];
        let b1 = span_get(&v1[1..], block << 1);
        let t1 = [b1, b1 + v1[1]];
        let v2 = &self.evals[log_dom - layer - 3];
        let b2 = span_get(&v2[1..], block << 2);
        let e0 = v2[1];
        let e1 = v2[2];
        let t2 = [b2, b2 + e0, b2 + e1, b2 + e0 + e1];
        (t0, t1, t2)
    }

    /// Derive the 15 twiddles for a fused 4-layer block at `(layer, block)`
    /// using O(1) XORs for the inner layers.
    #[inline]
    fn twiddles_4layer(&self, layer: usize, block: usize) -> [F128; 15] {
        let log_dom = self.log_domain_size();
        let t0 = span_get(&self.evals[log_dom - layer - 1][1..], block);
        let v1 = &self.evals[log_dom - layer - 2];
        let b1 = span_get(&v1[1..], block << 1);
        let v2 = &self.evals[log_dom - layer - 3];
        let b2 = span_get(&v2[1..], block << 2);
        let e2_0 = v2[1];
        let e2_1 = v2[2];
        let b2_1 = b2 + e2_0;
        let v3 = &self.evals[log_dom - layer - 4];
        let b3 = span_get(&v3[1..], block << 3);
        let e3_0 = v3[1];
        let e3_1 = v3[2];
        let e3_2 = v3[3];
        let b3_1 = b3 + e3_0;
        let b3_2 = b3 + e3_1;
        let b3_3 = b3_1 + e3_1;
        [
            t0,
            b1,
            b1 + v1[1],
            b2,
            b2_1,
            b2 + e2_1,
            b2_1 + e2_1,
            b3,
            b3_1,
            b3_2,
            b3_3,
            b3 + e3_2,
            b3_1 + e3_2,
            b3_2 + e3_2,
            b3_3 + e3_2,
        ]
    }

    /// Forward additive NTT in place. `data.len()` must be `2^log_d` for some
    /// `log_d ≤ log_domain_size()`. Layer `l ∈ [0, log_d)` is processed in
    /// order (neighbors-last: top layer first).
    ///
    /// Dispatches to the cache-blocked batched implementation when available
    /// and the buffer is large enough to benefit; otherwise falls back to the
    /// per-layer parallel path or scalar.
    pub fn forward_transform(&self, data: &mut [F128]) {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            self.forward_transform_batched(data);
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
        {
            self.forward_transform_scalar(data);
        }
    }

    /// Interleaved forward NTT: process `num_ntts` independent NTTs in
    /// position-major SoA layout.
    ///
    /// `data` layout: `data[pos * num_ntts + lane]` for `pos ∈ 0..2^log_d`,
    /// `lane ∈ 0..num_ntts`. Each "lane" is an independent NTT instance over
    /// the same domain; all `num_ntts` instances share the twiddle structure
    /// (same `self.twiddle(layer, block)` is applied to every lane at the
    /// corresponding butterfly).
    ///
    /// `num_ntts` must be a positive integer (need NOT be a power of two — the
    /// integer-lane commit path passes an arbitrary `t`). `data.len()` must
    /// equal `(1 << log_d) * num_ntts` for some `log_d ≤ log_domain_size()`.
    ///
    /// This produces the SAME RS code per lane as `forward_transform`, with
    /// FRI-compatible twiddles. The SoA layout is what makes each Merkle leaf
    /// = one position across all `num_ntts` lanes (= contiguous slice of
    /// `num_ntts` F_{2^128} elements).
    pub fn forward_transform_interleaved(&self, data: &mut [F128], num_ntts: usize) {
        self.forward_transform_interleaved_from_layer(data, num_ntts, 0);
    }

    /// Split point between the top (full-buffer sweep) and deep
    /// (cache-resident sub-group) passes of the interleaved parallel NTT.
    ///
    /// Cache heuristic: target sub-group size = 2 MB total bytes. Each
    /// position is `num_ntts × 16` bytes, so positions per sub-group =
    /// 2^21 / (num_ntts · 16). With num_ntts=1: 2^17 positions. With
    /// num_ntts=32: 2^12 positions. (Without this scaling, sub-groups at
    /// num_ntts=32 would be 64 MB and overflow L2 cache.)
    ///
    /// Parallelism floor: the cache heuristic alone yields `n_top == 0` for a
    /// mid-size transform whose whole codeword fits the 2 MB budget, running
    /// it fully serial — e.g. the recursive Ligerito commits (~1 ms of NTT
    /// each, previously 1.0× across threads). When the transform is big
    /// enough to amortize rayon overhead, raise `n_top` so the deep-layer
    /// split produces ~one sub-NTT per worker thread (capped to keep each
    /// sub-NTT ≥ 2^MIN_SUB_LOG positions). The large initial PCS commit is
    /// unaffected: its cache split already exceeds this floor. The floor
    /// (log_d ≥ 12) is the measured dispatch-vs-compute crossover for
    /// num_ntts≈8 recursive commits: at log_d=12 parallelizing cuts the NTT
    /// ~0.22 → ~0.08 ms, but at log_d=10 the rayon dispatch costs more than
    /// the ~0.04 ms of work, so those stay scalar.
    fn interleaved_n_top(&self, log_d: usize, num_ntts: usize) -> usize {
        const TARGET_SUBGROUP_LOG_BYTES: usize = 21;
        // `num_ntts` need not be a power of two (integer-lane commit). Round
        // the lane count UP to a power of two for the cache-blocking heuristic
        // so an integer `t` blocks exactly like the padded `2^ceil(log2 t)`
        // (measured: this recovers the full per-lane efficiency — a floor-log2
        // here left t=46 with oversized 3 MB sub-groups and ~15% slower than
        // ideal). Only affects the sub-group SIZE (a tuning knob), never
        // correctness.
        let log_bytes_per_position = 4 + ceil_log2(num_ntts);
        let target_log_positions = TARGET_SUBGROUP_LOG_BYTES.saturating_sub(log_bytes_per_position);
        let cache_n_top = log_d.saturating_sub(target_log_positions);
        const PARALLEL_FLOOR_LOG_D: usize = 12;
        const MIN_SUB_LOG: usize = 8;
        if log_d >= PARALLEL_FLOOR_LOG_D {
            let want_subs_log = log2_pow2(rayon::current_num_threads().next_power_of_two());
            let max_n_top = log_d.saturating_sub(MIN_SUB_LOG);
            cache_n_top.max(want_subs_log.min(max_n_top))
        } else {
            cache_n_top
        }
    }

    /// Effective top/deep split for a transform starting at `start_layer`.
    ///
    /// On x86_64 with fused-4 kernels, when the remaining top layer count
    /// `n_top - start_layer` is `1 (mod 4)` (e.g., 5 at m=29, 9 at m=33, 13 at
    /// m=37), absorbing one layer into the L3-resident deep sub-tree (2 MiB ->
    /// 4 MiB, which immediately splits via fused-4 into 256 KiB L2 sub-trees)
    /// eliminates an entire full-buffer DRAM sweep.
    fn interleaved_n_top_for(&self, log_d: usize, num_ntts: usize, start_layer: usize) -> usize {
        let n_top = self.interleaved_n_top(log_d, num_ntts);
        let fused4_ok = cfg!(all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            any(target_feature = "avx512f", target_feature = "avx2")
        ));
        if fused4_ok
            && n_top > start_layer
            && (n_top - start_layer) % 4 == 1
            && (1usize << (n_top - 1)) >= 2 * rayon::current_num_threads().max(1)
        {
            n_top - 1
        } else {
            n_top
        }
    }

    /// RS-encode a message directly: `data` receives the forward interleaved
    /// NTT of the zero-padded coefficient vector `[msg, 0, …, 0]`, with the
    /// blow-up `data.len() / msg.len() = 2^r` giving the inverse rate.
    ///
    /// The first `r` layers on `[msg, 0, …, 0]` are pure copies (butterfly
    /// with `v = 0` gives `(u, u)`), so their post-state is `2^r` replicas of
    /// `msg`. Rather than materializing that state (a full-buffer write pass
    /// that the next layer immediately re-reads), the first fused top pass
    /// here reads its four input rows straight from `msg`, copies them into
    /// the destination rows, and butterflies them in place while the lines
    /// are L1-hot — DRAM sees one write per line, and the standalone
    /// replicate pass disappears. Shapes the fused-2 top pass cannot serve
    /// fall back to an internal replicate + [`Self::forward_transform_interleaved_from_layer`],
    /// (`data`'s prior contents may be arbitrary; every slot is written).
    /// Whether the ranked radix-8 top applies: the streaming commit's
    /// rate-1/2 shape on NEON (dual from-message first pass + hetero tiles).
    fn ranked_top_from_message_ok(log_d: usize, num_ntts: usize, reps: usize) -> bool {
        cfg!(all(target_arch = "aarch64", target_feature = "aes"))
            && reps == 2
            && log_d >= 13
            && (2..=64).contains(&num_ntts)
            && num_ntts.is_power_of_two()
    }

    /// Ranked top for the streaming commit's rate-1/2 shape: layers 1..9 as
    /// three radix-8 passes. Layer 1 is fused with the fill — the
    /// dual-destination from-message kernel reads the witness ONCE and
    /// produces BOTH replica blocks (block 0 on the XOR-only zero-root
    /// chain), staging outputs in L1 tiles and emitting sequential
    /// non-temporal row bursts so the fresh destination lines skip their
    /// RFO. Layers 4 and 7 are in-place fused-3 sweeps. Every pass
    /// distributes row tiles across the current pool AND the utility-QoS
    /// E-core helpers ([`crate::run_hetero_chunks`]). The caller continues
    /// with the ordinary deep pass from layer 10. Bit-identical to
    /// replicate + per-layer passes (same butterflies per element).
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    fn ranked_top_from_message(&self, msg: &[F128], data: &mut [F128], num_ntts: usize) {
        let log_d = log2_pow2(data.len() / num_ntts);
        let block_twiddles = |layer: usize, block: usize| -> [F128; 7] {
            let mut tw = [F128 { lo: 0, hi: 0 }; 7];
            tw[0] = self.twiddle(layer, block);
            for s in 0..2 {
                tw[1 + s] = self.twiddle(layer + 1, 2 * block + s);
            }
            for s in 0..4 {
                tw[3 + s] = self.twiddle(layer + 2, 4 * block + s);
            }
            tw
        };
        const ROWS_PER_TILE: usize = 128;

        // Layer-1 dual pass from the message: two blocks, identical input.
        {
            let block_size = 1usize << (log_d - 1);
            let eighth = block_size >> 3;
            debug_assert_eq!(msg.len(), block_size * num_ntts);
            let t_zero = block_twiddles(1, 0);
            let t_gen = block_twiddles(1, 1);
            let tiles = eighth.div_ceil(ROWS_PER_TILE);
            let block_elems = block_size * num_ntts;
            let src = msg.as_ptr() as usize;
            let dst = data.as_mut_ptr() as usize;
            crate::run_hetero_chunks(tiles, |tile| {
                let row_start = tile * ROWS_PER_TILE;
                let row_end = (row_start + ROWS_PER_TILE).min(eighth);
                // SAFETY: each tile owns a disjoint row group; the two
                // destination blocks are the disjoint halves of `data`;
                // `msg` is only read. Which worker runs a tile cannot
                // change its output.
                unsafe {
                    let d0 = dst as *mut F128;
                    let d1 = d0.add(block_elems);
                    for row in row_start..row_end {
                        kernels::butterfly_fused_3layer_dual_from_src_row(
                            src as *const F128,
                            d0,
                            d1,
                            eighth,
                            num_ntts,
                            row,
                            &t_zero,
                            &t_gen,
                        );
                    }
                }
            });
        }

        // Layers 4 and 7: in-place radix-8 hetero passes.
        for layer in [4usize, 7] {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let eighth = block_size >> 3;
            let twiddles: Vec<[F128; 7]> =
                (0..num_blocks).map(|b| block_twiddles(layer, b)).collect();
            let tiles_per_block = eighth.div_ceil(ROWS_PER_TILE);
            let block_elems = block_size * num_ntts;
            let base = data.as_mut_ptr() as usize;
            crate::run_hetero_chunks(num_blocks * tiles_per_block, |job| {
                let block = job / tiles_per_block;
                let tile = job % tiles_per_block;
                let row_start = tile * ROWS_PER_TILE;
                let row_end = (row_start + ROWS_PER_TILE).min(eighth);
                // SAFETY: (block, tile) jobs own pairwise-disjoint row
                // groups; twiddle slices are shared read-only.
                unsafe {
                    kernels::butterfly_fused_3layer_rows(
                        (base as *mut F128).add(block * block_elems),
                        eighth,
                        num_ntts,
                        row_start,
                        row_end,
                        &twiddles[block],
                        block == 0,
                    );
                }
            });
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    fn ranked_top_from_message(&self, _msg: &[F128], _data: &mut [F128], _num_ntts: usize) {
        unreachable!("ranked top is NEON-gated");
    }

    pub fn forward_transform_interleaved_from_message(
        &self,
        data: &mut [F128],
        msg: &[F128],
        num_ntts: usize,
    ) {
        self.forward_transform_interleaved_from_message_with(data, msg, num_ntts, None)
    }

    /// [`Self::forward_transform_interleaved_from_message`] with the deep
    /// pass's per-sub-group completion hook (see
    /// [`Self::forward_transform_interleaved_parallel_from_layer_with`]) —
    /// the streaming commit needs both the fill fusion and the hook.
    pub fn forward_transform_interleaved_from_message_with(
        &self,
        data: &mut [F128],
        msg: &[F128],
        num_ntts: usize,
        on_sub: Option<&(dyn Fn(usize, &[F128]) + Sync)>,
    ) {
        let n_total = data.len();
        assert!(num_ntts.is_power_of_two() && num_ntts > 0);
        assert_eq!(n_total % msg.len(), 0);
        let reps = n_total / msg.len();
        assert!(reps.is_power_of_two() && reps >= 2, "need a blow-up ≥ 2");
        assert_eq!(msg.len() % num_ntts, 0);
        let start_layer = log2_pow2(reps);
        let log_d = log2_pow2(n_total / num_ntts);
        assert!(log_d <= self.log_domain_size());

        // Ranked radix-8 top (streaming-commit shape): fill + layers 1..9 in
        // three hetero passes, then the ordinary deep pass from layer 10.
        // The deep entry must not sit above the pass's own cache split, or
        // layers 10..n_top would be skipped — huge shapes keep the fused-2
        // path.
        if Self::ranked_top_from_message_ok(log_d, num_ntts, reps)
            && self.interleaved_n_top(log_d, num_ntts) <= 10
        {
            self.ranked_top_from_message(msg, data, num_ntts);
            self.forward_transform_interleaved_parallel_from_layer_with(data, num_ntts, 10, on_sub);
            return;
        }

        let n_top = self.interleaved_n_top(log_d, num_ntts);
        let block_size = 1usize << (log_d - start_layer);
        // The fused first pass needs: the parallel path engaged, at least two
        // top layers left after the copy layers, quarterable blocks, and the
        // x86 fused-4 pass not claiming these layers (it fuses 4 at a time
        // starting at `start_layer`, which the src-copy wrapper doesn't
        // implement — x86 keeps the replicate path).
        let fused4_ok = cfg!(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ));
        let fuse_fill =
            !fused4_ok && log_d >= 8 && n_top > 0 && start_layer + 2 <= n_top && block_size >= 4;
        if !fuse_fill {
            replicate_interleaved(data, msg);
            self.forward_transform_interleaved_parallel_from_layer_with(
                data,
                num_ntts,
                start_layer,
                on_sub,
            );
            return;
        }

        // First fused-2 pass (layers start_layer, start_layer+1), sourcing
        // every block's rows from `msg`: each layer-`start_layer` block is
        // exactly one would-be replica, so its input rows are `msg`'s rows.
        let quarter = block_size >> 2;
        let block_bytes = block_size * num_ntts;
        for block in 0..reps {
            let t_outer = self.twiddle(start_layer, block);
            let t_inner_a = self.twiddle(start_layer + 1, 2 * block);
            let t_inner_b = self.twiddle(start_layer + 1, 2 * block + 1);
            let start = block * block_bytes;
            butterfly_interleaved_fused_2layer_par_rows_from_src(
                &mut data[start..start + block_bytes],
                msg,
                t_outer,
                t_inner_a,
                t_inner_b,
                quarter,
                num_ntts,
            );
        }
        self.forward_transform_interleaved_parallel_from_layer_with(
            data,
            num_ntts,
            start_layer + 2,
            on_sub,
        );
    }

    /// Forward interleaved NTT starting at `start_layer`, assuming the first
    /// `start_layer` layers have already been applied to `data`.
    ///
    /// The RS-encoding use case: with `log_inv_rate = r` the upper
    /// `(2^r − 1)/2^r` of the coefficient buffer is zero, so each of the first
    /// `r` layers degenerates to a copy (butterfly with `v = 0` gives
    /// `(u, u)`). The caller replicates the message into all `2^r` sub-blocks
    /// — which IS the exact post-layer-`r` state — and skips those layers'
    /// reads and multiplies here.
    pub fn forward_transform_interleaved_from_layer(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) {
        self.forward_transform_interleaved_live_from_layer(data, num_ntts, num_ntts, start_layer);
    }

    /// [`Self::forward_transform_interleaved_from_layer`] transforming only
    /// the FIRST `live` lanes of every position; lanes `live..num_ntts` must
    /// be IDENTICALLY ZERO on entry. Zero is a fixed point of the butterfly
    /// (`u = 0, v = 0 → (0, 0)`), so the bounded transform leaves the buffer
    /// byte-identical to what the full transform would produce — it skips
    /// the arithmetic and memory traffic of lanes whose codeword is already
    /// in place. This is the integer-lane commit's DEAD-LANE SKIP: a pinned
    /// lane count above the content's (the envelope's `lanes*`) commits
    /// trailing all-zero lanes, and their encode is free.
    pub fn forward_transform_interleaved_live_from_layer(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        live: usize,
        start_layer: usize,
    ) {
        // `num_ntts` may be any positive integer (integer-lane commit): the
        // per-lane butterfly kernels iterate over the lane stride, and the
        // SIMD kernels handle the `num_ntts % SIMD_WIDTH` tail lanes with the
        // portable path. Only `n_total / num_ntts` (the per-lane length) must
        // be a power of two.
        assert!(num_ntts > 0);
        assert!(live <= num_ntts, "live lanes are a prefix of the stride");
        let n_total = data.len();
        assert_eq!(n_total % num_ntts, 0);
        let log_d = log2_pow2(n_total / num_ntts);
        assert!(log_d <= self.log_domain_size());
        assert!(start_layer <= log_d);
        debug_assert!(
            live == num_ntts
                || data
                    .chunks_exact(num_ntts)
                    .all(|row| row[live..].iter().all(|w| w.is_zero())),
            "dead lanes must be identically zero"
        );
        if live == 0 {
            return; // an all-zero message's codeword is already in place
        }

        // Scalar; SIMD/parallel variants below dispatch from `forward_transform_interleaved`
        // on supported targets.
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        ))]
        {
            self.interleaved_parallel_live_from_layer(data, num_ntts, live, start_layer, None);
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        )))]
        {
            self.interleaved_scalar_live_from_layer(data, num_ntts, live, start_layer);
        }
    }

    /// Scalar reference for the interleaved forward NTT.
    pub fn forward_transform_interleaved_scalar(&self, data: &mut [F128], num_ntts: usize) {
        self.forward_transform_interleaved_scalar_from_layer(data, num_ntts, 0);
    }

    /// Scalar interleaved forward NTT from `start_layer` (see
    /// [`Self::forward_transform_interleaved_from_layer`]).
    pub fn forward_transform_interleaved_scalar_from_layer(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) {
        self.interleaved_scalar_live_from_layer(data, num_ntts, num_ntts, start_layer);
    }

    /// Scalar interleaved forward NTT over the first `live` lanes of the
    /// `num_ntts`-lane stride (dead lanes stay untouched — they must be zero,
    /// see [`Self::forward_transform_interleaved_live_from_layer`]).
    fn interleaved_scalar_live_from_layer(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        live: usize,
        start_layer: usize,
    ) {
        let n_total = data.len();
        let log_d = log2_pow2(n_total / num_ntts);

        for layer in start_layer..log_d {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let block_size_half = block_size >> 1;
            let block_size_bytes = block_size * num_ntts;
            for block in 0..num_blocks {
                let twiddle = self.twiddle(layer, block);
                let block_start = block * block_size_bytes;
                // Butterfly pairs (top, bot) at positions (row, row + block_size_half)
                // within the block. Each "position" holds num_ntts lanes side-by-side.
                for row in 0..block_size_half {
                    let off_top = block_start + row * num_ntts;
                    let off_bot = off_top + block_size_half * num_ntts;
                    for lane in 0..live {
                        let v = data[off_bot + lane];
                        let new_u = data[off_top + lane] + v * twiddle;
                        data[off_top + lane] = new_u;
                        data[off_bot + lane] = v + new_u;
                    }
                }
            }
        }
    }

    /// Parallel + NEON interleaved forward NTT. Cache-blocks the same way as
    /// `forward_transform_batched`: top layers process the full SoA buffer with
    /// per-block parallelism; deep layers process each sub-NTT-group in cache.
    ///
    /// Internally calls [`forward_transform_interleaved_scalar`] for very small
    /// inputs to avoid rayon overhead; for large inputs it uses an in-place
    /// scalar butterfly per lane (per-lane vectorization is future work — the
    /// big win at large `m` is cache locality + thread parallelism).
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    ))]
    pub fn forward_transform_interleaved_parallel(&self, data: &mut [F128], num_ntts: usize) {
        self.forward_transform_interleaved_parallel_from_layer(data, num_ntts, 0);
    }

    /// Parallel interleaved forward NTT from `start_layer` (see
    /// [`Self::forward_transform_interleaved_from_layer`]).
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    ))]
    pub fn forward_transform_interleaved_parallel_from_layer(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) {
        self.interleaved_parallel_live_from_layer(data, num_ntts, num_ntts, start_layer, None);
    }

    /// [`Self::forward_transform_interleaved_parallel_from_layer`] with an
    /// optional per-sub-group completion hook: `on_sub(start_element, sub)`
    /// runs inside the deep pass's task right after that sub-group's final
    /// layer, while its lines are still cache-hot. Positions in a sub-group
    /// are final once its deep loop ends (all remaining layers pair within
    /// the sub-group), so the hook sees finished codeword data. Fallback
    /// paths (scalar / no deep split) invoke it once over the whole buffer.
    pub fn forward_transform_interleaved_parallel_from_layer_with(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        on_sub: Option<&(dyn Fn(usize, &[F128]) + Sync)>,
    ) {
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        ))]
        {
            self.interleaved_parallel_live_from_layer(
                data,
                num_ntts,
                num_ntts,
                start_layer,
                on_sub,
            );
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        )))]
        {
            // Portable targets have no deep split: transform in place and
            // hand the hook the whole finished buffer once.
            self.interleaved_scalar_live_from_layer(data, num_ntts, num_ntts, start_layer);
            if let Some(cb) = on_sub {
                cb(0, data);
            }
        }
    }

    /// Forward interleaved NTT directly from a **lane-major** message `q`
    /// (`q[lane * d + pos]` for `lane ∈ 0..num_ntts`, `pos ∈ 0..d`), writing
    /// the complete RS codeword into `data` (whose prior contents may be
    /// arbitrary).
    ///
    /// On AVX2+VPCLMULQDQ targets, fuses the lane-major transpose + `2^r`
    /// replication directly with the first fused-4 top NTT pass: reads `q`
    /// once in 4×4 in-register transposed tiles and writes all `2^r` replica
    /// blocks in one pass, then continues the remaining layers from
    /// `start_layer + 4` with the optional per-sub-group completion hook
    /// `on_sub`. Dead trailing lanes `[live..num_ntts)` are zeroed in place
    /// and skipped in subsequent NTT passes.
    pub fn forward_transform_interleaved_from_lane_major_with(
        &self,
        data: &mut [F128],
        q: &[F128],
        num_ntts: usize,
        live: usize,
        d: usize,
        on_sub: Option<&(dyn Fn(usize, &[F128]) + Sync)>,
    ) {
        assert!(num_ntts > 0);
        assert!(live <= num_ntts, "live lanes are a prefix of the stride");
        assert!(d.is_power_of_two() && d > 0);
        assert!(q.len() >= num_ntts * d);
        let n_total = data.len();
        assert_eq!(n_total % num_ntts, 0);
        let n_positions = n_total / num_ntts;
        assert_eq!(n_positions % d, 0);
        let reps = n_positions / d;
        assert!(reps.is_power_of_two() && reps >= 2, "need a blow-up >= 2");
        let start_layer = log2_pow2(reps);
        let log_d = log2_pow2(n_positions);
        assert!(log_d <= self.log_domain_size());

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            not(target_feature = "avx512f")
        ))]
        {
            let n_top = self.interleaved_n_top_for(log_d, num_ntts, start_layer);
            if log_d >= 8 && n_top > 0 && start_layer + 4 <= n_top && d >= 16 {
                let twiddles: Vec<[F128; 15]> = (0..reps)
                    .map(|b| self.twiddles_4layer(start_layer, b))
                    .collect();
                let sixteenth = d >> 4;
                // Size each tile so `16 * tile_rows * num_ntts * 16 B` stays
                // L2-resident (<= 256 KiB; 16 rows at 64 lanes = 256 KiB, and
                // each point's transpose slice is 16 KiB <= 32 KiB L1D).
                let l2_rows = ((256 << 10) / (16 * num_ntts * 16)).clamp(4, 32);
                let tile_rows = (l2_rows & !3).max(4);
                let num_tiles = sixteenth.div_ceil(tile_rows);
                let q_addr = q.as_ptr() as usize;
                let cw_addr = data.as_mut_ptr() as usize;
                if num_tiles <= 1 || sixteenth < 64 {
                    // SAFETY: single tile covers 0..sixteenth; valid lengths asserted above.
                    unsafe {
                        kernels::butterfly_fused_4layer_from_lane_major_tile(
                            q_addr as *const F128,
                            cw_addr as *mut F128,
                            d,
                            num_ntts,
                            live,
                            0,
                            sixteenth,
                            &twiddles,
                        );
                    }
                } else {
                    (0..num_tiles).into_par_iter().for_each(|tile| {
                        let row_start = tile * tile_rows;
                        let row_end = (row_start + tile_rows).min(sixteenth);
                        // SAFETY: distinct tiles own disjoint row ranges `row_start..row_end`
                        // across every replica block; `q` is read-only.
                        unsafe {
                            kernels::butterfly_fused_4layer_from_lane_major_tile(
                                q_addr as *const F128,
                                cw_addr as *mut F128,
                                d,
                                num_ntts,
                                live,
                                row_start,
                                row_end,
                                &twiddles,
                            );
                        }
                    });
                }
                self.interleaved_parallel_live_from_layer(
                    data,
                    num_ntts,
                    live,
                    start_layer + 4,
                    on_sub,
                );
                return;
            }
        }

        // Fallback: L1-tiled lane-major transpose + replicate, then ordinary NTT.
        replicate_lane_major_tiled(data, q, num_ntts, d);
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        ))]
        {
            self.interleaved_parallel_live_from_layer(data, num_ntts, live, start_layer, on_sub);
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        )))]
        {
            if live > 0 {
                self.interleaved_scalar_live_from_layer(data, num_ntts, live, start_layer);
            }
            if let Some(cb) = on_sub {
                cb(0, data);
            }
        }
    }

    /// Evaluate `live` lane-major novel-basis polynomials
    /// (`q[lane * d + pos]` for `lane ∈ 0..num_lanes`, `pos ∈ 0..d`) at the
    /// interleaved RS positions `queries` (`pos < d << log_inv_rate`).
    ///
    /// Returns `rows[qi][lane]` (`queries.len()` rows, each of length
    /// `num_lanes`, with dead lanes `live..num_lanes` zero) **bit-identical**
    /// to taking row `pos` from
    /// [`Self::forward_transform_interleaved_from_lane_major_with`].
    ///
    /// Instead of computing the full `(d << log_inv_rate)` codeword or doing
    /// `O(queries.len() * d * live)` direct inner products, runs a pruned LCH
    /// NTT per top-level replica block `b0 ∈ 0..(1 << log_inv_rate)` inside a
    /// reusable `<= 2 GiB` working buffer and skips every child subtree with
    /// zero queries.
    pub fn eval_positions_from_lane_major(
        &self,
        q: &[F128],
        num_lanes: usize,
        live: usize,
        d: usize,
        log_inv_rate: usize,
        queries: &[usize],
    ) -> Vec<Vec<F128>> {
        assert!(num_lanes > 0);
        assert!(live <= num_lanes, "live lanes are a prefix of the stride");
        assert!(d.is_power_of_two() && d > 0);
        assert!(q.len() >= live * d);
        let reps = 1usize << log_inv_rate;
        let c0 = log2_pow2(d);
        let start_layer = log_inv_rate;
        let log_d = c0 + log_inv_rate;
        assert!(log_d <= self.log_domain_size());
        let n_positions = d << log_inv_rate;

        if queries.is_empty() {
            return Vec::new();
        }
        for &pos in queries {
            assert!(pos < n_positions, "query position {pos} >= {n_positions}");
        }
        if live == 0 {
            return vec![vec![F128::ZERO; num_lanes]; queries.len()];
        }

        // Deduplicate & sort query positions while preserving original mapping.
        let mut order: Vec<(usize, usize)> =
            queries.iter().copied().enumerate().map(|(i, p)| (p, i)).collect();
        order.sort_unstable_by_key(|&(p, _)| p);
        let mut unique_qs: Vec<usize> = Vec::with_capacity(order.len());
        let mut q_to_unique = vec![0usize; queries.len()];
        for &(pos, orig_i) in &order {
            if unique_qs.last().copied() != Some(pos) {
                unique_qs.push(pos);
            }
            q_to_unique[orig_i] = unique_qs.len() - 1;
        }
        let u = unique_qs.len();
        let mut unique_rows = vec![F128::ZERO; u * num_lanes];

        const MAX_ELEMS: usize = 1usize << 27;

        let c0 = log2_pow2(d);
        let fused4_ok = cfg!(all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            any(target_feature = "avx512f", target_feature = "avx2")
        ));

        if c0 < 4 {
            let batch_cap = live;
            let mut buf = vec![F128::ZERO; d * batch_cap];
            let mut cursor = 0usize;
            for b0 in 0..reps {
                if cursor == unique_qs.len() {
                    break;
                }
                let block_start_pos = b0 * d;
                let block_end_pos = block_start_pos + d;
                let rel_end = unique_qs[cursor..].partition_point(|&p| p < block_end_pos);
                if rel_end == 0 {
                    continue;
                }
                let u_lo = cursor;
                let u_hi = cursor + rel_end;
                cursor = u_hi;

                for p in 0..d {
                    let row = &mut buf[p * batch_cap..(p + 1) * batch_cap];
                    for lane in 0..live {
                        row[lane] = q[lane * d + p];
                    }
                }
                let node = PrunedNode {
                    sub: &mut buf,
                    base_pos: block_start_pos,
                    global_block: b0,
                    qs: &unique_qs[u_lo..u_hi],
                    out: &mut unique_rows[u_lo * num_lanes..u_hi * num_lanes],
                };
                self.run_pruned_nodes(
                    start_layer,
                    log_d,
                    batch_cap,
                    live,
                    num_lanes,
                    0,
                    fused4_ok,
                    vec![node],
                );
            }
        } else if c0 < 12 {
            self.eval_positions_pruned_top4(
                q,
                num_lanes,
                live,
                d,
                start_layer,
                log_d,
                &unique_qs,
                &mut unique_rows,
                fused4_ok,
                MAX_ELEMS,
            );
        } else {
            let num_active_d8 = count_active_blocks(&unique_qs, d >> 8);
            if c0 >= 16 && num_active_d8 <= 256 {
                self.eval_positions_pruned_top12(
                    q,
                    num_lanes,
                    live,
                    d,
                    start_layer,
                    log_d,
                    &unique_qs,
                    &mut unique_rows,
                    fused4_ok,
                    MAX_ELEMS,
                );
            } else {
                self.eval_positions_pruned_top8(
                    q,
                    num_lanes,
                    live,
                    d,
                    start_layer,
                    log_d,
                    &unique_qs,
                    &mut unique_rows,
                    fused4_ok,
                    MAX_ELEMS,
                );
            }
        }

        q_to_unique
            .into_iter()
            .map(|ui| unique_rows[ui * num_lanes..(ui + 1) * num_lanes].to_vec())
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_positions_pruned_top4(
        &self,
        q: &[F128],
        num_lanes: usize,
        live: usize,
        d: usize,
        start_layer: usize,
        log_d: usize,
        unique_qs: &[usize],
        unique_rows: &mut [F128],
        fused4_ok: bool,
        max_elems: usize,
    ) {
        struct B0Top4 {
            tw1: [F128; 15],
            active_i0_mask: u16,
            leaf_idx: [usize; 16],
        }

        let sub_d = d >> 4;
        let leaves = collect_active_leaves(unique_qs, sub_d);
        let groups = group_leaves_by_b0(&leaves, 4, sub_d, max_elems);
        let nr = sub_d.min(16);
        let num_tiles = sub_d / nr;

        for (g_lo, g_hi) in groups {
            let group_leaves = &leaves[g_lo..g_hi];
            let max_lanes = (max_elems / (group_leaves.len() * sub_d).max(1)).max(1);
            let batch_cap = live.min(4).min(max_lanes).max(1);

            let mut b0s: Vec<B0Top4> = Vec::new();
            let mut cur_b0 = usize::MAX;
            for (rel_i, leaf) in group_leaves.iter().enumerate() {
                let b0 = leaf.global_block >> 4;
                let i0 = leaf.global_block & 15;
                if b0 != cur_b0 {
                    cur_b0 = b0;
                    b0s.push(B0Top4 {
                        tw1: self.twiddles_4layer(start_layer, b0),
                        active_i0_mask: 0,
                        leaf_idx: [usize::MAX; 16],
                    });
                }
                let entry = b0s.last_mut().expect("b0 pushed");
                entry.active_i0_mask |= 1u16 << i0;
                entry.leaf_idx[i0] = rel_i;
            }

            let u_lo = group_leaves[0].u_lo;
            let u_hi = group_leaves.last().expect("nonempty group").u_hi;
            let mut leaf_buf = crate::scratch::slab_take_f128(group_leaves.len() * sub_d * batch_cap);

            let mut l0 = 0usize;
            while l0 < live {
                let batch_live = (live - l0).min(batch_cap);
                let q_batch = &q[l0 * d..(l0 + batch_live) * d];
                let leaf_ptr = leaf_buf.as_mut_ptr() as usize;

                let run_tile = |t0: &mut [F128], work: &mut [F128], tile: usize| {
                    let row_start = tile * nr;
                    // SAFETY: `q_batch` has `batch_live * d` elems, `t0`/`work` have `16 * nr * batch_cap`
                    // elems, and distinct `tile`s write disjoint `[row_start..row_start + nr)` slices.
                    unsafe {
                        kernels::transpose_lane_major_pts_tile(
                            q_batch.as_ptr(),
                            t0.as_mut_ptr(),
                            d,
                            batch_cap,
                            batch_live,
                            sub_d,
                            row_start,
                            16,
                            nr,
                        );
                        for b0 in &b0s {
                            kernels::butterfly_fused_4layer_rows_io(
                                t0.as_ptr(),
                                work.as_mut_ptr(),
                                nr,
                                batch_cap,
                                batch_live,
                                0,
                                nr,
                                &b0.tw1,
                            );
                            let mut m0 = b0.active_i0_mask;
                            while m0 != 0 {
                                let i0 = m0.trailing_zeros() as usize;
                                m0 &= m0 - 1;
                                let leaf_i = b0.leaf_idx[i0];
                                let dst_off = (leaf_i * sub_d + row_start) * batch_cap;
                                core::ptr::copy_nonoverlapping(
                                    work.as_ptr().add(i0 * nr * batch_cap),
                                    (leaf_ptr as *mut F128).add(dst_off),
                                    nr * batch_cap,
                                );
                            }
                        }
                    }
                };

                if num_tiles <= 1 || group_leaves.len() * sub_d < 4096 {
                    let mut t0 = vec![F128::ZERO; 16 * nr * batch_cap];
                    let mut work = vec![F128::ZERO; 16 * nr * batch_cap];
                    for tile in 0..num_tiles {
                        run_tile(&mut t0, &mut work, tile);
                    }
                } else {
                    (0..num_tiles).into_par_iter().for_each_init(
                        || {
                            (
                                vec![F128::ZERO; 16 * nr * batch_cap],
                                vec![F128::ZERO; 16 * nr * batch_cap],
                            )
                        },
                        |(t0, work), tile| run_tile(t0, work, tile),
                    );
                }

                let init_nodes = build_pruned_nodes(
                    &mut leaf_buf,
                    sub_d,
                    batch_cap,
                    group_leaves,
                    unique_qs,
                    &mut unique_rows[u_lo * num_lanes..u_hi * num_lanes],
                    num_lanes,
                );
                self.run_pruned_nodes(
                    start_layer + 4,
                    log_d,
                    batch_cap,
                    batch_live,
                    num_lanes,
                    l0,
                    fused4_ok,
                    init_nodes,
                );

                l0 += batch_cap;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_positions_pruned_top8(
        &self,
        q: &[F128],
        num_lanes: usize,
        live: usize,
        d: usize,
        start_layer: usize,
        log_d: usize,
        unique_qs: &[usize],
        unique_rows: &mut [F128],
        fused4_ok: bool,
        max_elems: usize,
    ) {
        struct B0Top8 {
            tw1: [F128; 15],
            active_i0_mask: u16,
            tw2: [[F128; 15]; 16],
            active_i1_masks: [u16; 16],
            leaf_idx: [[usize; 16]; 16],
        }

        let sub_d = d >> 8;
        let leaves = collect_active_leaves(unique_qs, sub_d);
        let groups = group_leaves_by_b0(&leaves, 8, sub_d, max_elems);
        let nr = sub_d.min(8);
        let num_tiles = sub_d / nr;

        for (g_lo, g_hi) in groups {
            let group_leaves = &leaves[g_lo..g_hi];
            let max_lanes = (max_elems / (group_leaves.len() * sub_d).max(1)).max(1);
            let batch_cap = live.min(4).min(max_lanes).max(1);

            let mut b0s: Vec<B0Top8> = Vec::new();
            let mut cur_b0 = usize::MAX;
            for (rel_i, leaf) in group_leaves.iter().enumerate() {
                let b0 = leaf.global_block >> 8;
                let i0 = (leaf.global_block >> 4) & 15;
                let i1 = leaf.global_block & 15;
                if b0 != cur_b0 {
                    cur_b0 = b0;
                    b0s.push(B0Top8 {
                        tw1: self.twiddles_4layer(start_layer, b0),
                        active_i0_mask: 0,
                        tw2: [[F128::ZERO; 15]; 16],
                        active_i1_masks: [0; 16],
                        leaf_idx: [[usize::MAX; 16]; 16],
                    });
                }
                let entry = b0s.last_mut().expect("b0 pushed");
                if (entry.active_i0_mask >> i0) & 1 == 0 {
                    entry.active_i0_mask |= 1u16 << i0;
                    entry.tw2[i0] = self.twiddles_4layer(start_layer + 4, (b0 << 4) + i0);
                }
                entry.active_i1_masks[i0] |= 1u16 << i1;
                entry.leaf_idx[i0][i1] = rel_i;
            }

            let u_lo = group_leaves[0].u_lo;
            let u_hi = group_leaves.last().expect("nonempty group").u_hi;
            let mut leaf_buf = crate::scratch::slab_take_f128(group_leaves.len() * sub_d * batch_cap);

            let mut l0 = 0usize;
            while l0 < live {
                let batch_live = (live - l0).min(batch_cap);
                let q_batch = &q[l0 * d..(l0 + batch_live) * d];
                let leaf_ptr = leaf_buf.as_mut_ptr() as usize;

                let run_tile = |t0: &mut [F128], work: &mut [F128], tile: usize| {
                    let row_start = tile * nr;
                    // SAFETY: `q_batch` has `batch_live * d` elems, `t0`/`work` have `256 * nr * batch_cap`
                    // elems, and distinct `tile`s write disjoint `[row_start..row_start + nr)` slices.
                    unsafe {
                        kernels::transpose_lane_major_pts_tile(
                            q_batch.as_ptr(),
                            t0.as_mut_ptr(),
                            d,
                            batch_cap,
                            batch_live,
                            sub_d,
                            row_start,
                            256,
                            nr,
                        );
                        for b0 in &b0s {
                            kernels::butterfly_fused_4layer_rows_io(
                                t0.as_ptr(),
                                work.as_mut_ptr(),
                                16 * nr,
                                batch_cap,
                                batch_live,
                                0,
                                16 * nr,
                                &b0.tw1,
                            );
                            let mut m0 = b0.active_i0_mask;
                            while m0 != 0 {
                                let i0 = m0.trailing_zeros() as usize;
                                m0 &= m0 - 1;
                                let i0_ptr = work.as_mut_ptr().add(i0 * 16 * nr * batch_cap);
                                kernels::butterfly_fused_4layer_rows(
                                    i0_ptr,
                                    nr,
                                    batch_cap,
                                    batch_live,
                                    0,
                                    nr,
                                    &b0.tw2[i0],
                                );
                                let mut m1 = b0.active_i1_masks[i0];
                                while m1 != 0 {
                                    let i1 = m1.trailing_zeros() as usize;
                                    m1 &= m1 - 1;
                                    let leaf_i = b0.leaf_idx[i0][i1];
                                    let dst_off = (leaf_i * sub_d + row_start) * batch_cap;
                                    core::ptr::copy_nonoverlapping(
                                        i0_ptr.add(i1 * nr * batch_cap),
                                        (leaf_ptr as *mut F128).add(dst_off),
                                        nr * batch_cap,
                                    );
                                }
                            }
                        }
                    }
                };

                if num_tiles <= 1 || group_leaves.len() * sub_d < 4096 {
                    let mut t0 = vec![F128::ZERO; 256 * nr * batch_cap];
                    let mut work = vec![F128::ZERO; 256 * nr * batch_cap];
                    for tile in 0..num_tiles {
                        run_tile(&mut t0, &mut work, tile);
                    }
                } else {
                    (0..num_tiles).into_par_iter().for_each_init(
                        || {
                            (
                                vec![F128::ZERO; 256 * nr * batch_cap],
                                vec![F128::ZERO; 256 * nr * batch_cap],
                            )
                        },
                        |(t0, work), tile| run_tile(t0, work, tile),
                    );
                }

                let init_nodes = build_pruned_nodes(
                    &mut leaf_buf,
                    sub_d,
                    batch_cap,
                    group_leaves,
                    unique_qs,
                    &mut unique_rows[u_lo * num_lanes..u_hi * num_lanes],
                    num_lanes,
                );
                self.run_pruned_nodes(
                    start_layer + 8,
                    log_d,
                    batch_cap,
                    batch_live,
                    num_lanes,
                    l0,
                    fused4_ok,
                    init_nodes,
                );

                l0 += batch_cap;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_positions_pruned_top12(
        &self,
        q: &[F128],
        num_lanes: usize,
        live: usize,
        d: usize,
        start_layer: usize,
        log_d: usize,
        unique_qs: &[usize],
        unique_rows: &mut [F128],
        fused4_ok: bool,
        max_elems: usize,
    ) {
        struct B0Top12 {
            tw1: [F128; 15],
            active_i0_mask: u16,
            tw2: [[F128; 15]; 16],
            active_i1_masks: [u16; 16],
            d8_idx: [[usize; 16]; 16],
        }
        struct D8Node {
            tw3: [F128; 15],
            active_i2_mask: u16,
            leaf_idx: [usize; 16],
        }

        let sub_d = d >> 12;
        let pt_stride = d >> 8;
        let leaves = collect_active_leaves(unique_qs, sub_d);
        let groups = group_leaves_by_b0(&leaves, 12, sub_d, max_elems);
        let nr = if sub_d >= 128 { 8 } else { 4 };
        let num_tiles = sub_d / nr;

        for (g_lo, g_hi) in groups {
            let group_leaves = &leaves[g_lo..g_hi];
            let max_lanes = (max_elems / (group_leaves.len() * sub_d).max(1)).max(1);
            let batch_cap = live.min(4).min(max_lanes).max(1);

            let mut b0s: Vec<B0Top12> = Vec::new();
            let mut d8s: Vec<D8Node> = Vec::new();
            let mut cur_b0 = usize::MAX;
            for (rel_i, leaf) in group_leaves.iter().enumerate() {
                let b0 = leaf.global_block >> 12;
                let i0 = (leaf.global_block >> 8) & 15;
                let i1 = (leaf.global_block >> 4) & 15;
                let i2 = leaf.global_block & 15;
                if b0 != cur_b0 {
                    cur_b0 = b0;
                    b0s.push(B0Top12 {
                        tw1: self.twiddles_4layer(start_layer, b0),
                        active_i0_mask: 0,
                        tw2: [[F128::ZERO; 15]; 16],
                        active_i1_masks: [0; 16],
                        d8_idx: [[usize::MAX; 16]; 16],
                    });
                }
                let entry = b0s.last_mut().expect("b0 pushed");
                if (entry.active_i0_mask >> i0) & 1 == 0 {
                    entry.active_i0_mask |= 1u16 << i0;
                    entry.tw2[i0] = self.twiddles_4layer(start_layer + 4, (b0 << 4) + i0);
                }
                if (entry.active_i1_masks[i0] >> i1) & 1 == 0 {
                    entry.active_i1_masks[i0] |= 1u16 << i1;
                    let d8i = d8s.len();
                    entry.d8_idx[i0][i1] = d8i;
                    d8s.push(D8Node {
                        tw3: self.twiddles_4layer(start_layer + 8, (b0 << 8) | (i0 << 4) | i1),
                        active_i2_mask: 0,
                        leaf_idx: [usize::MAX; 16],
                    });
                }
                let d8i = entry.d8_idx[i0][i1];
                d8s[d8i].active_i2_mask |= 1u16 << i2;
                d8s[d8i].leaf_idx[i2] = rel_i;
            }

            let u_lo = group_leaves[0].u_lo;
            let u_hi = group_leaves.last().expect("nonempty group").u_hi;
            let mut leaf_buf = crate::scratch::slab_take_f128(group_leaves.len() * sub_d * batch_cap);

            let mut l0 = 0usize;
            while l0 < live {
                let batch_live = (live - l0).min(batch_cap);
                let q_batch = &q[l0 * d..(l0 + batch_live) * d];
                let leaf_ptr = leaf_buf.as_mut_ptr() as usize;

                let run_tile = |t0: &mut [F128], work: &mut [F128], stage: &mut [F128], tile: usize| {
                    let row_start = tile * nr;
                    // SAFETY: `q_batch` has `batch_live * d` elems, `t0`/`work` have `256 * nr * batch_cap`
                    // elems, `stage` has `d8s.len() * 16 * nr * batch_cap` elems, and distinct `tile`s
                    // write disjoint `[row_start..row_start + nr)` slices of `leaf_buf`.
                    unsafe {
                        for i2 in 0..16 {
                            kernels::transpose_lane_major_pts_tile(
                                q_batch.as_ptr(),
                                t0.as_mut_ptr(),
                                d,
                                batch_cap,
                                batch_live,
                                pt_stride,
                                i2 * sub_d + row_start,
                                256,
                                nr,
                            );
                            for b0 in &b0s {
                                kernels::butterfly_fused_4layer_rows_io(
                                    t0.as_ptr(),
                                    work.as_mut_ptr(),
                                    16 * nr,
                                    batch_cap,
                                    batch_live,
                                    0,
                                    16 * nr,
                                    &b0.tw1,
                                );
                                let mut m0 = b0.active_i0_mask;
                                while m0 != 0 {
                                    let i0 = m0.trailing_zeros() as usize;
                                    m0 &= m0 - 1;
                                    let i0_ptr = work.as_mut_ptr().add(i0 * 16 * nr * batch_cap);
                                    kernels::butterfly_fused_4layer_rows(
                                        i0_ptr,
                                        nr,
                                        batch_cap,
                                        batch_live,
                                        0,
                                        nr,
                                        &b0.tw2[i0],
                                    );
                                    let mut m1 = b0.active_i1_masks[i0];
                                    while m1 != 0 {
                                        let i1 = m1.trailing_zeros() as usize;
                                        m1 &= m1 - 1;
                                        let d8i = b0.d8_idx[i0][i1];
                                        core::ptr::copy_nonoverlapping(
                                            i0_ptr.add(i1 * nr * batch_cap),
                                            stage.as_mut_ptr().add((d8i * 16 + i2) * nr * batch_cap),
                                            nr * batch_cap,
                                        );
                                    }
                                }
                            }
                        }
                        for (d8i, d8) in d8s.iter().enumerate() {
                            let s_ptr = stage.as_mut_ptr().add(d8i * 16 * nr * batch_cap);
                            kernels::butterfly_fused_4layer_rows(
                                s_ptr,
                                nr,
                                batch_cap,
                                batch_live,
                                0,
                                nr,
                                &d8.tw3,
                            );
                            let mut m2 = d8.active_i2_mask;
                            while m2 != 0 {
                                let i2 = m2.trailing_zeros() as usize;
                                m2 &= m2 - 1;
                                let leaf_i = d8.leaf_idx[i2];
                                let dst_off = (leaf_i * sub_d + row_start) * batch_cap;
                                core::ptr::copy_nonoverlapping(
                                    s_ptr.add(i2 * nr * batch_cap),
                                    (leaf_ptr as *mut F128).add(dst_off),
                                    nr * batch_cap,
                                );
                            }
                        }
                    }
                };

                let stage_elems = d8s.len() * 16 * nr * batch_cap;
                if num_tiles <= 1 {
                    let mut t0 = vec![F128::ZERO; 256 * nr * batch_cap];
                    let mut work = vec![F128::ZERO; 256 * nr * batch_cap];
                    let mut stage = vec![F128::ZERO; stage_elems];
                    for tile in 0..num_tiles {
                        run_tile(&mut t0, &mut work, &mut stage, tile);
                    }
                } else {
                    (0..num_tiles).into_par_iter().for_each_init(
                        || {
                            (
                                vec![F128::ZERO; 256 * nr * batch_cap],
                                vec![F128::ZERO; 256 * nr * batch_cap],
                                vec![F128::ZERO; stage_elems],
                            )
                        },
                        |(t0, work, stage), tile| run_tile(t0, work, stage, tile),
                    );
                }

                let init_nodes = build_pruned_nodes(
                    &mut leaf_buf,
                    sub_d,
                    batch_cap,
                    group_leaves,
                    unique_qs,
                    &mut unique_rows[u_lo * num_lanes..u_hi * num_lanes],
                    num_lanes,
                );
                self.run_pruned_nodes(
                    start_layer + 12,
                    log_d,
                    batch_cap,
                    batch_live,
                    num_lanes,
                    l0,
                    fused4_ok,
                    init_nodes,
                );

                l0 += batch_cap;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pruned_nodes<'a>(
        &self,
        mut layer: usize,
        log_d: usize,
        batch_cap: usize,
        batch_live: usize,
        num_lanes: usize,
        l0: usize,
        fused4_ok: bool,
        mut nodes: Vec<PrunedNode<'a>>,
    ) {
        const FRONTIER_MAX_BLOCK: usize = 4096;

        while !nodes.is_empty() {
            let remaining = log_d - layer;
            if remaining == 0 {
                for node in nodes {
                    debug_assert_eq!(node.qs.len(), 1);
                    node.out[l0..l0 + batch_live].copy_from_slice(&node.sub[..batch_live]);
                }
                return;
            }

            let block_size = 1usize << remaining;
            if block_size <= FRONTIER_MAX_BLOCK {
                nodes.into_par_iter().for_each(|node| {
                    self.deep_pruned_subtree_serial(
                        node.sub,
                        node.base_pos,
                        layer,
                        log_d,
                        node.global_block,
                        batch_cap,
                        batch_live,
                        node.qs,
                        node.out,
                        num_lanes,
                        l0,
                        fused4_ok,
                    );
                });
                return;
            }

            let step = if fused4_ok && block_size >= 16 {
                match remaining {
                    1 => 1,
                    2 => 2,
                    3 => 3,
                    4 => 4,
                    5 | 6 | 9 => 3,
                    _ => 4,
                }
            } else {
                let halfwidth_start = log_d.saturating_sub(3);
                if layer + 2 <= halfwidth_start && block_size >= 4 {
                    2
                } else {
                    1
                }
            };

            match step {
                4 => {
                    let sixteenth = block_size >> 4;
                    let twiddles: Vec<[F128; 15]> =
                        nodes.iter().map(|n| self.twiddles_4layer(layer, n.global_block)).collect();
                    let total_rows = nodes.len() * sixteenth;
                    let threads = rayon::current_num_threads().max(1);
                    let tile_rows = (total_rows / (4 * threads)).clamp(1, 64);
                    let tiles_per_node = sixteenth.div_ceil(tile_rows);
                    let total_jobs = nodes.len() * tiles_per_node;
                    let node_ptrs: Vec<usize> =
                        nodes.iter_mut().map(|n| n.sub.as_mut_ptr() as usize).collect();

                    if total_rows < 256 || total_jobs <= 1 {
                        for (ni, tw) in twiddles.iter().enumerate() {
                            // SAFETY: `node_ptrs[ni]` points to `16 * sixteenth * batch_cap` elems.
                            unsafe {
                                butterfly_fused_4layer_rows(
                                    node_ptrs[ni] as *mut F128,
                                    sixteenth,
                                    batch_cap,
                                    batch_live,
                                    0,
                                    sixteenth,
                                    tw,
                                );
                            }
                        }
                    } else {
                        (0..total_jobs).into_par_iter().for_each(|job| {
                            let ni = job / tiles_per_node;
                            let tile = job % tiles_per_node;
                            let row_start = tile * tile_rows;
                            let row_end = (row_start + tile_rows).min(sixteenth);
                            let tw = &twiddles[ni];
                            // SAFETY: distinct `(ni, tile)` own pairwise-disjoint row ranges across
                            // disjoint node slices.
                            unsafe {
                                butterfly_fused_4layer_rows(
                                    node_ptrs[ni] as *mut F128,
                                    sixteenth,
                                    batch_cap,
                                    batch_live,
                                    row_start,
                                    row_end,
                                    tw,
                                );
                            }
                        });
                    }
                }
                2 => {
                    let quarter = block_size >> 2;
                    let layer_val = layer;
                    nodes.par_iter_mut().for_each(|node| {
                        let (t_outer, t_inner_a, t_inner_b) =
                            self.twiddles_2layer(layer_val, node.global_block);
                        butterfly_interleaved_fused_2layer_serial(
                            node.sub,
                            t_outer,
                            t_inner_a,
                            t_inner_b,
                            quarter,
                            batch_cap,
                            batch_live,
                        );
                    });
                }
                _ => {
                    let half = block_size >> 1;
                    let layer_val = layer;
                    nodes.par_iter_mut().for_each(|node| {
                        let tw = self.twiddle(layer_val, node.global_block);
                        butterfly_interleaved_block(
                            node.sub,
                            tw,
                            half,
                            batch_cap,
                            batch_live,
                        );
                    });
                }
            }

            let mut next_nodes = Vec::with_capacity(nodes.len() * (1usize << step).min(16));
            for node in nodes {
                split_pruned_node(
                    node.sub,
                    node.base_pos,
                    node.global_block,
                    block_size,
                    batch_cap,
                    step,
                    node.qs,
                    node.out,
                    num_lanes,
                    &mut next_nodes,
                );
            }
            nodes = next_nodes;
            layer += step;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn deep_pruned_subtree_serial(
        &self,
        sub: &mut [F128],
        base_pos: usize,
        layer: usize,
        log_d: usize,
        global_block: usize,
        batch_cap: usize,
        batch_live: usize,
        qs: &[usize],
        out: &mut [F128],
        num_lanes: usize,
        l0: usize,
        fused4_ok: bool,
    ) {
        let remaining = log_d - layer;
        if remaining == 0 {
            debug_assert_eq!(qs.len(), 1);
            out[l0..l0 + batch_live].copy_from_slice(&sub[..batch_live]);
            return;
        }

        let block_size = 1usize << remaining;
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        ))]
        let step = if fused4_ok {
            match remaining {
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                5 | 6 | 9 => 3,
                _ => 4,
            }
        } else {
            let halfwidth_start = log_d.saturating_sub(3);
            if layer + 2 <= halfwidth_start && block_size >= 4 {
                2
            } else {
                1
            }
        };
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        )))]
        let step = {
            let _ = fused4_ok;
            1usize
        };

        match step {
            4 => {
                let sixteenth = block_size >> 4;
                let tw = self.twiddles_4layer(layer, global_block);
                // SAFETY: `sub` has length `16 * sixteenth * batch_cap`, `batch_live <= batch_cap`.
                unsafe {
                    butterfly_fused_4layer_rows(
                        sub.as_mut_ptr(),
                        sixteenth,
                        batch_cap,
                        batch_live,
                        0,
                        sixteenth,
                        &tw,
                    );
                }
            }
            #[cfg(any(
                all(target_arch = "aarch64", target_feature = "aes"),
                all(target_arch = "x86_64", target_feature = "pclmulqdq"),
            ))]
            3 => {
                let eighth = block_size >> 3;
                let (t0, t1, t2) = self.twiddles_3layer(layer, global_block);
                // SAFETY: `sub` has length `8 * eighth * batch_cap`, `batch_live <= batch_cap`.
                unsafe {
                    butterfly_fused_3layer_tile(
                        sub.as_mut_ptr(),
                        eighth,
                        batch_cap,
                        batch_live,
                        0,
                        eighth,
                        t0,
                        &t1,
                        &t2,
                    );
                }
            }
            2 => {
                let quarter = block_size >> 2;
                let (t_outer, t_inner_a, t_inner_b) = self.twiddles_2layer(layer, global_block);
                butterfly_interleaved_fused_2layer_serial(
                    sub,
                    t_outer,
                    t_inner_a,
                    t_inner_b,
                    quarter,
                    batch_cap,
                    batch_live,
                );
            }
            _ => {
                let half = block_size >> 1;
                let twiddle = self.twiddle(layer, global_block);
                butterfly_interleaved_block(sub, twiddle, half, batch_cap, batch_live);
            }
        }

        let next_layer = layer + step;
        let child_count = 1usize << step;
        let child_block = block_size >> step;
        let child_len = child_block * batch_cap;
        let mut rem_qs = qs;
        let mut rem_out = out;
        for (c, child_sub) in sub.chunks_exact_mut(child_len).enumerate().take(child_count) {
            if rem_qs.is_empty() {
                break;
            }
            let child_base = base_pos + c * child_block;
            let child_end = child_base + child_block;
            let count = rem_qs.partition_point(|&p| p < child_end);
            if count == 0 {
                continue;
            }
            let (c_qs, rest_qs) = rem_qs.split_at(count);
            let (c_out, rest_out) = rem_out.split_at_mut(count * num_lanes);
            rem_qs = rest_qs;
            rem_out = rest_out;
            self.deep_pruned_subtree_serial(
                child_sub,
                child_base,
                next_layer,
                log_d,
                (global_block << step) + c,
                batch_cap,
                batch_live,
                c_qs,
                c_out,
                num_lanes,
                l0,
                fused4_ok,
            );
        }
        debug_assert!(rem_qs.is_empty());
    }

    /// Parallel interleaved forward NTT over the first `live` lanes (dead
    /// lanes stay untouched — they must be zero, see
    /// [`Self::forward_transform_interleaved_live_from_layer`]), with the
    /// optional per-sub-group hook of
    /// [`Self::forward_transform_interleaved_parallel_from_layer_with`].
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    ))]
    fn interleaved_parallel_live_from_layer(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        live: usize,
        start_layer: usize,
        on_sub: Option<&(dyn Fn(usize, &[F128]) + Sync)>,
    ) {
        if live == 0 {
            if let Some(cb) = on_sub {
                cb(0, data);
            }
            return;
        }
        let n_total = data.len();
        let log_d = log2_pow2(n_total / num_ntts);

        let n_top = self.interleaved_n_top_for(log_d, num_ntts, start_layer);
        if n_top == 0 || log_d < 8 {
            self.interleaved_scalar_live_from_layer(data, num_ntts, live, start_layer);
            if let Some(cb) = on_sub {
                cb(0, data);
            }
            return;
        }

        // Top layers: full-buffer sweeps with flat (block, row_tile) Rayon
        // parallelism (one parallel dispatch per fused pass, zero inter-block
        // barriers). On x86_64 with VPCLMULQDQ (AVX2 or AVX-512), fuse up to 4
        // layers per sweep and pick step sizes from {4, 3, 2, 1} so we achieve
        // ceil(rem/4) DRAM passes with no leftover 1-layer sweep.
        let fused4_ok = cfg!(all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            any(target_feature = "avx512f", target_feature = "avx2")
        ));
        let fused3_ok = var_os("FLOCK_NTT_NO_FUSED3").is_none();
        let threads = current_num_threads().max(1);
        let mut layer = start_layer.min(n_top);
        while layer < n_top {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let block_elems = block_size * num_ntts;
            let rem = n_top - layer;

            let step = if fused4_ok && block_size >= 16 {
                match rem {
                    1 => 1,
                    2 => 2,
                    3 => 3,
                    4 => 4,
                    5 | 6 | 9 => 3,
                    _ => 4,
                }
            } else if fused3_ok && rem >= 3 && block_size >= 8 {
                3
            } else if rem >= 2 && block_size >= 4 {
                2
            } else {
                1
            };

            match step {
                4 => {
                    let sixteenth = block_size >> 4;
                    let twiddles: Vec<[F128; 15]> = (0..num_blocks)
                        .map(|b| self.twiddles_4layer(layer, b))
                        .collect();
                    let total_rows = num_blocks * sixteenth;
                    let tile_rows = (total_rows / (4 * threads)).clamp(1, 64);
                    let tiles_per_block = sixteenth.div_ceil(tile_rows);
                    let total_jobs = num_blocks * tiles_per_block;
                    let base = data.as_mut_ptr() as usize;
                    if total_rows < 256 || total_jobs <= 1 {
                        for (block, tw) in twiddles.iter().enumerate() {
                            // SAFETY: disjoint block slice inside `data`; `live <= num_ntts`.
                            unsafe {
                                butterfly_fused_4layer_rows(
                                    (base as *mut F128).add(block * block_elems),
                                    sixteenth,
                                    num_ntts,
                                    live,
                                    0,
                                    sixteenth,
                                    tw,
                                );
                            }
                        }
                    } else {
                        (0..total_jobs).into_par_iter().for_each(|job| {
                            let block = job / tiles_per_block;
                            let tile = job % tiles_per_block;
                            let row_start = tile * tile_rows;
                            let row_end = (row_start + tile_rows).min(sixteenth);
                            // SAFETY: (block, tile) pairs own pairwise-disjoint row ranges.
                            unsafe {
                                butterfly_fused_4layer_rows(
                                    (base as *mut F128).add(block * block_elems),
                                    sixteenth,
                                    num_ntts,
                                    live,
                                    row_start,
                                    row_end,
                                    &twiddles[block],
                                );
                            }
                        });
                    }
                }
                3 => {
                    let eighth = block_size >> 3;
                    let twiddles: Vec<(F128, [F128; 2], [F128; 4])> = (0..num_blocks)
                        .map(|b| self.twiddles_3layer(layer, b))
                        .collect();
                    let total_rows = num_blocks * eighth;
                    let tile_rows = (total_rows / (4 * threads)).clamp(1, 64);
                    let tiles_per_block = eighth.div_ceil(tile_rows);
                    let total_jobs = num_blocks * tiles_per_block;
                    let base = data.as_mut_ptr() as usize;
                    if total_rows < 256 || total_jobs <= 1 {
                        for (block, (t0, t1, t2)) in twiddles.iter().enumerate() {
                            // SAFETY: disjoint block slice inside `data`.
                            unsafe {
                                butterfly_fused_3layer_tile(
                                    (base as *mut F128).add(block * block_elems),
                                    eighth,
                                    num_ntts,
                                    live,
                                    0,
                                    eighth,
                                    *t0,
                                    t1,
                                    t2,
                                );
                            }
                        }
                    } else {
                        (0..total_jobs).into_par_iter().for_each(|job| {
                            let block = job / tiles_per_block;
                            let tile = job % tiles_per_block;
                            let row_start = tile * tile_rows;
                            let row_end = (row_start + tile_rows).min(eighth);
                            let (t0, ref t1, ref t2) = twiddles[block];
                            // SAFETY: (block, tile) pairs own pairwise-disjoint row ranges.
                            unsafe {
                                butterfly_fused_3layer_tile(
                                    (base as *mut F128).add(block * block_elems),
                                    eighth,
                                    num_ntts,
                                    live,
                                    row_start,
                                    row_end,
                                    t0,
                                    t1,
                                    t2,
                                );
                            }
                        });
                    }
                }
                2 => {
                    let quarter = block_size >> 2;
                    let twiddles: Vec<(F128, F128, F128)> = (0..num_blocks)
                        .map(|b| self.twiddles_2layer(layer, b))
                        .collect();
                    let total_rows = num_blocks * quarter;
                    let tile_rows = (total_rows / (4 * threads)).clamp(1, 64);
                    let tiles_per_block = quarter.div_ceil(tile_rows);
                    let total_jobs = num_blocks * tiles_per_block;
                    let base = data.as_mut_ptr() as usize;
                    if total_rows < 256 || total_jobs <= 1 {
                        for (block, &(t_outer, t_inner_a, t_inner_b)) in twiddles.iter().enumerate()
                        {
                            // SAFETY: disjoint block slice inside `data`.
                            unsafe {
                                butterfly_fused_2layer_tile(
                                    (base as *mut F128).add(block * block_elems),
                                    quarter,
                                    num_ntts,
                                    live,
                                    0,
                                    quarter,
                                    t_outer,
                                    t_inner_a,
                                    t_inner_b,
                                );
                            }
                        }
                    } else {
                        (0..total_jobs).into_par_iter().for_each(|job| {
                            let block = job / tiles_per_block;
                            let tile = job % tiles_per_block;
                            let row_start = tile * tile_rows;
                            let row_end = (row_start + tile_rows).min(quarter);
                            let (t_outer, t_inner_a, t_inner_b) = twiddles[block];
                            // SAFETY: (block, tile) pairs own pairwise-disjoint row ranges.
                            unsafe {
                                butterfly_fused_2layer_tile(
                                    (base as *mut F128).add(block * block_elems),
                                    quarter,
                                    num_ntts,
                                    live,
                                    row_start,
                                    row_end,
                                    t_outer,
                                    t_inner_a,
                                    t_inner_b,
                                );
                            }
                        });
                    }
                }
                _ => {
                    let half = block_size >> 1;
                    let twiddles: Vec<F128> =
                        (0..num_blocks).map(|b| self.twiddle(layer, b)).collect();
                    let total_rows = num_blocks * half;
                    let tile_rows = (total_rows / (4 * threads)).clamp(1, 128);
                    let tiles_per_block = half.div_ceil(tile_rows);
                    let total_jobs = num_blocks * tiles_per_block;
                    let base = data.as_mut_ptr() as usize;
                    if total_rows < 512 || total_jobs <= 1 {
                        for (block, &t) in twiddles.iter().enumerate() {
                            let start = block * block_elems;
                            butterfly_interleaved_block(
                                &mut data[start..start + block_elems],
                                t,
                                half,
                                num_ntts,
                                live,
                            );
                        }
                    } else {
                        (0..total_jobs).into_par_iter().for_each(|job| {
                            let block = job / tiles_per_block;
                            let tile = job % tiles_per_block;
                            let row_start = tile * tile_rows;
                            let row_end = (row_start + tile_rows).min(half);
                            let t = twiddles[block];
                            // SAFETY: (block, tile) pairs own pairwise-disjoint row pairs.
                            unsafe {
                                let bptr = (base as *mut F128).add(block * block_elems);
                                let off_bot = half * num_ntts;
                                for r in row_start..row_end {
                                    let o = r * num_ntts;
                                    let top = core::slice::from_raw_parts_mut(bptr.add(o), live);
                                    let bot = core::slice::from_raw_parts_mut(
                                        bptr.add(o + off_bot),
                                        live,
                                    );
                                    butterfly_row_pair(top, bot, t);
                                }
                            }
                        });
                    }
                }
            }
            layer += step;
        }

        // Deep layers: each Rayon worker owns an L3-sized sub-group (~2 MiB)
        // and recurses depth-first through L2 (~256 KiB) and L1 (~32 KiB)
        // sub-trees so every layer after the first stays completely in cache.
        let sub_size_positions = 1usize << (log_d - n_top);
        let sub_bytes = sub_size_positions * num_ntts;
        let eff_start = n_top.max(start_layer);
        let skip_levels = eff_start - n_top;

        let deep = |data: &mut [F128]| {
            data.par_chunks_mut(sub_bytes)
                .enumerate()
                .for_each(|(sub_idx, sub_data)| {
                    let sub_base = sub_idx * sub_bytes;
                    if eff_start >= log_d {
                        if let Some(cb) = on_sub {
                            cb(sub_base, sub_data);
                        }
                        return;
                    }
                    if skip_levels == 0 {
                        self.deep_subtree_with_hook(
                            sub_data,
                            sub_base,
                            n_top,
                            log_d,
                            sub_idx,
                            num_ntts,
                            live,
                            fused4_ok,
                            on_sub,
                        );
                    } else {
                        let sub_blocks = 1usize << skip_levels;
                        let child_len = sub_bytes >> skip_levels;
                        for c in 0..sub_blocks {
                            let child_off = c * child_len;
                            self.deep_subtree_with_hook(
                                &mut sub_data[child_off..child_off + child_len],
                                sub_base + child_off,
                                eff_start,
                                log_d,
                                (sub_idx << skip_levels) + c,
                                num_ntts,
                                live,
                                fused4_ok,
                                on_sub,
                            );
                        }
                    }
                });
        };
        let n_subs = data.len() / sub_bytes;
        let use_all_cores = std::mem::size_of_val(data) >= (64 << 20) && {
            let pool = all_core_pool();
            pool.current_num_threads() > current_num_threads()
                && n_subs >= 4 * pool.current_num_threads()
        };
        if use_all_cores {
            all_core_pool().install(|| deep(data));
        } else {
            deep(data);
        }
    }

    /// Recursive depth-first L3 -> L2 -> L1 cache-blocked sub-tree execution.
    ///
    /// On x86_64 with VPCLMULQDQ, executes `ceil(remaining/4)` fused passes
    /// with step sizes in `{4, 3, 2, 1}` (small-twiddle fast paths are built
    /// directly into the fused-4/3/2 kernels) and recurses depth-first into
    /// each child slice so L2 (<= 256 KiB) and L1 (<= 32 KiB) sub-trees stay
    /// resident until completely finished. When `on_sub` is provided, invokes
    /// it right as each L2-sized (<= 256 KiB) sub-tree completes so leaf
    /// hashing reads straight from L2 cache.
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn deep_subtree_with_hook(
        &self,
        sub: &mut [F128],
        sub_base: usize,
        layer: usize,
        log_d: usize,
        global_block: usize,
        num_ntts: usize,
        live: usize,
        fused4_ok: bool,
        on_sub: Option<&(dyn Fn(usize, &[F128]) + Sync)>,
    ) {
        // Trigger `on_sub` at the L2 boundary (<= 256 KiB) so inline leaf
        // hashing reads finished leaves straight out of private L2 cache.
        const L2_HOOK_MAX_BYTES: usize = 256 << 10;
        let sub_size_bytes = std::mem::size_of_val(sub);
        if on_sub.is_some() && sub_size_bytes <= L2_HOOK_MAX_BYTES {
            self.deep_subtree_with_hook(
                sub,
                sub_base,
                layer,
                log_d,
                global_block,
                num_ntts,
                live,
                fused4_ok,
                None,
            );
            if let Some(cb) = on_sub {
                cb(sub_base, sub);
            }
            return;
        }

        let remaining = log_d - layer;
        if remaining == 0 {
            if let Some(cb) = on_sub {
                cb(sub_base, sub);
            }
            return;
        }

        let block_size = 1usize << remaining;
        let step = if fused4_ok {
            match remaining {
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                5 | 6 | 9 => 3,
                _ => 4,
            }
        } else {
            // Non-x86 targets (aarch64): keep fused-2 above the bottom 3
            // half-width layers where `mul_small_twiddle` runs single-layer.
            let halfwidth_start = log_d.saturating_sub(3);
            if layer + 2 <= halfwidth_start && block_size >= 4 {
                2
            } else {
                1
            }
        };

        match step {
            4 => {
                let sixteenth = block_size >> 4;
                let tw = self.twiddles_4layer(layer, global_block);
                // SAFETY: `sub` has length `16 * sixteenth * num_ntts`, `live <= num_ntts`.
                unsafe {
                    butterfly_fused_4layer_rows(
                        sub.as_mut_ptr(),
                        sixteenth,
                        num_ntts,
                        live,
                        0,
                        sixteenth,
                        &tw,
                    );
                }
            }
            3 => {
                let eighth = block_size >> 3;
                let (t0, t1, t2) = self.twiddles_3layer(layer, global_block);
                // SAFETY: `sub` has length `8 * eighth * num_ntts`, `live <= num_ntts`.
                unsafe {
                    butterfly_fused_3layer_tile(
                        sub.as_mut_ptr(),
                        eighth,
                        num_ntts,
                        live,
                        0,
                        eighth,
                        t0,
                        &t1,
                        &t2,
                    );
                }
            }
            2 => {
                let quarter = block_size >> 2;
                let (t_outer, t_inner_a, t_inner_b) = self.twiddles_2layer(layer, global_block);
                butterfly_interleaved_fused_2layer_serial(
                    sub, t_outer, t_inner_a, t_inner_b, quarter, num_ntts, live,
                );
            }
            _ => {
                let half = block_size >> 1;
                let twiddle = self.twiddle(layer, global_block);
                butterfly_interleaved_block(sub, twiddle, half, num_ntts, live);
            }
        }

        let next_layer = layer + step;
        if next_layer < log_d {
            let child_count = 1usize << step;
            let child_len = sub.len() >> step;
            for c in 0..child_count {
                let child_off = c * child_len;
                self.deep_subtree_with_hook(
                    &mut sub[child_off..child_off + child_len],
                    sub_base + child_off,
                    next_layer,
                    log_d,
                    (global_block << step) + c,
                    num_ntts,
                    live,
                    fused4_ok,
                    on_sub,
                );
            }
        } else if let Some(cb) = on_sub {
            cb(sub_base, sub);
        }
    }

    /// Scalar reference implementation. Used as the test oracle and on
    /// platforms without NEON+PMULL.
    pub fn forward_transform_scalar(&self, data: &mut [F128]) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        for layer in 0..log_d {
            let num_blocks = 1usize << layer;
            let block_size_half = 1usize << (log_d - layer - 1);
            for block in 0..num_blocks {
                let twiddle = self.twiddle(layer, block);
                let block_start = block << (log_d - layer);
                for idx0 in block_start..(block_start + block_size_half) {
                    let idx1 = idx0 | block_size_half;
                    // Forward butterfly: u += v·twiddle; v += u.
                    let v = data[idx1];
                    let new_u = data[idx0] + v * twiddle;
                    data[idx0] = new_u;
                    data[idx1] = v + new_u;
                }
            }
        }
    }

    /// Inverse of [`Self::forward_transform_scalar`]: evaluations back to
    /// LCH-basis coefficients. Layers run in reverse with the same twiddles;
    /// each butterfly inverts as `v = v' + u'; u = u' + v·twiddle`. In char 2
    /// the additive butterfly is involutive up to this reordering, so no
    /// scaling pass is needed.
    pub fn inverse_transform_scalar(&self, data: &mut [F128]) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        for layer in (0..log_d).rev() {
            let num_blocks = 1usize << layer;
            let block_size_half = 1usize << (log_d - layer - 1);
            for block in 0..num_blocks {
                let twiddle = self.twiddle(layer, block);
                let block_start = block << (log_d - layer);
                for idx0 in block_start..(block_start + block_size_half) {
                    let idx1 = idx0 | block_size_half;
                    let u = data[idx0];
                    let v = data[idx1] + u;
                    data[idx0] = u + v * twiddle;
                    data[idx1] = v;
                }
            }
        }
    }

    /// Single-threaded NEON forward transform (uses `ghash_mul_vec2_neon` to
    /// batch 2 butterflies per PMULL pair).
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    pub fn forward_transform_neon(&self, data: &mut [F128]) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        for layer in 0..log_d {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let block_size_half = block_size >> 1;
            // SAFETY: target_feature = "aes" enabled at compile time.
            unsafe {
                if block_size_half >= 2 {
                    // Within-block: batch 2 pairs with shared twiddle.
                    for block in 0..num_blocks {
                        let twiddle = self.twiddle(layer, block);
                        let block_start = block * block_size;
                        let chunk = &mut data[block_start..block_start + block_size];
                        butterfly_neon_block(chunk, twiddle, block_size_half);
                    }
                } else {
                    // Deepest layer (half = 1): batch across 2 adjacent blocks
                    // (different twiddles). Handle odd tail with scalar when
                    // num_blocks = 1 (only happens at log_d = 1).
                    debug_assert_eq!(block_size_half, 1);
                    let mut block = 0;
                    while block + 1 < num_blocks {
                        let t_a = self.twiddle(layer, block);
                        let t_b = self.twiddle(layer, block + 1);
                        butterfly_neon_block_pair(data, block * 2, t_a, t_b);
                        block += 2;
                    }
                    // Scalar tail (num_blocks odd — only when num_blocks = 1).
                    while block < num_blocks {
                        let twiddle = self.twiddle(layer, block);
                        let idx0 = block * 2;
                        let idx1 = idx0 + 1;
                        let v = data[idx1];
                        let new_u = data[idx0] + v * twiddle;
                        data[idx0] = new_u;
                        data[idx1] = v + new_u;
                        block += 1;
                    }
                }
            }
        }
    }

    /// Rayon-parallel + NEON forward transform.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    pub fn forward_transform_parallel(&self, data: &mut [F128]) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        // For small data (or shallow layers with few large blocks), the rayon
        // overhead exceeds the gain — fall back to the NEON single-thread path.
        const PARALLEL_THRESHOLD_LOG: usize = 14; // 2^14 = 16K elements (256 KB)
        if log_d <= PARALLEL_THRESHOLD_LOG {
            self.forward_transform_neon(data);
            return;
        }

        for layer in 0..log_d {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let block_size_half = block_size >> 1;

            // Parallelize across blocks when there are enough; otherwise process
            // sequentially with NEON (still fast for small block counts).
            if num_blocks >= 4 && block_size_half >= 2 {
                let twiddles: Vec<F128> = (0..num_blocks).map(|b| self.twiddle(layer, b)).collect();
                data.par_chunks_mut(block_size)
                    .zip(twiddles.par_iter())
                    .for_each(|(chunk, &twiddle)| {
                        // SAFETY: aes target feature enabled.
                        unsafe { butterfly_neon_block(chunk, twiddle, block_size_half) };
                    });
            } else if block_size_half >= 2 {
                // Few large blocks — process sequentially with NEON.
                // SAFETY: aes target feature enabled.
                unsafe {
                    for block in 0..num_blocks {
                        let twiddle = self.twiddle(layer, block);
                        let block_start = block * block_size;
                        butterfly_neon_block(
                            &mut data[block_start..block_start + block_size],
                            twiddle,
                            block_size_half,
                        );
                    }
                }
            } else {
                // Deepest layer (half = 1): need num_blocks ≥ 2 to batch
                // pairs; if there are at least 2 blocks, batch across them.
                // (When num_blocks < 2, fall back to NEON-single-thread which
                // handles the trivial cases.)
                debug_assert_eq!(block_size_half, 1);
                if num_blocks >= 2 {
                    let twiddles: Vec<F128> =
                        (0..num_blocks).map(|b| self.twiddle(layer, b)).collect();
                    data.par_chunks_mut(4).zip(twiddles.par_chunks(2)).for_each(
                        |(chunk, twiddle_pair)| {
                            // SAFETY: aes target feature enabled.
                            unsafe {
                                butterfly_neon_block_pair_chunk(
                                    chunk,
                                    twiddle_pair[0],
                                    twiddle_pair[1],
                                )
                            };
                        },
                    );
                } else {
                    let twiddle = self.twiddle(layer, 0);
                    let v = data[1];
                    let new_u = data[0] + v * twiddle;
                    data[0] = new_u;
                    data[1] = v + new_u;
                }
            }
        }
    }

    /// Cache-blocked + parallel + NEON forward transform.
    ///
    /// **Strategy**: decompose the NTT into two stages so the deep layers
    /// (which dominate work) operate on sub-buffers small enough to fit in L2
    /// cache, avoiding the DRAM round-trip per layer.
    ///
    /// 1. **Top layers** (layers `0..n_top`): each layer touches the full buffer
    ///    in one sweep. Bandwidth-bound; parallelize across blocks.
    /// 2. **Deep layers** (layers `n_top..log_d`): treat the data as `2^n_top`
    ///    independent sub-NTTs, each of size `2^(log_d − n_top)`. For each
    ///    sub-NTT, process ALL remaining layers in one cache-resident pass.
    ///    Parallelize across sub-NTTs via rayon.
    ///
    /// `n_top` is chosen so each sub-NTT is `≈ 2 MB` (= `2^17` F_{2^128} ≈ 2 MB).
    /// For `log_d ≤ 17` the whole NTT fits in cache and we fall back to the
    /// per-layer parallel path.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    pub fn forward_transform_batched(&self, data: &mut [F128]) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        // Target sub-NTT size: 2^17 F_{2^128} = 2 MB. Tunable.
        const TARGET_SUB_NTT_LOG: usize = 17;
        if log_d <= TARGET_SUB_NTT_LOG {
            self.forward_transform_parallel(data);
            return;
        }
        let n_top = log_d - TARGET_SUB_NTT_LOG;
        let sub_ntt_size = 1usize << (log_d - n_top);

        // ---- Stage 1: top layers (full-buffer, bandwidth-bound).
        for layer in 0..n_top {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let block_size_half = block_size >> 1;

            if num_blocks >= 4 {
                let twiddles: Vec<F128> = (0..num_blocks).map(|b| self.twiddle(layer, b)).collect();
                data.par_chunks_mut(block_size)
                    .zip(twiddles.par_iter())
                    .for_each(|(chunk, &t)| {
                        // SAFETY: aes target feature enabled.
                        unsafe { butterfly_neon_block(chunk, t, block_size_half) };
                    });
            } else {
                // Few large blocks at very top layers: sequential NEON.
                unsafe {
                    for block in 0..num_blocks {
                        let t = self.twiddle(layer, block);
                        let block_start = block * block_size;
                        butterfly_neon_block(
                            &mut data[block_start..block_start + block_size],
                            t,
                            block_size_half,
                        );
                    }
                }
            }
        }

        // ---- Stage 2: deep layers as parallel cache-resident sub-NTTs.
        data.par_chunks_mut(sub_ntt_size)
            .enumerate()
            .for_each(|(sub_idx, sub_data)| {
                for layer in n_top..log_d {
                    let layer_in_sub = layer - n_top;
                    let num_blocks_in_sub = 1usize << layer_in_sub;
                    let block_size = 1usize << (log_d - layer);
                    let block_size_half = block_size >> 1;

                    for block_in_sub in 0..num_blocks_in_sub {
                        let global_block = sub_idx * num_blocks_in_sub + block_in_sub;
                        let twiddle = self.twiddle(layer, global_block);
                        let block_start = block_in_sub * block_size;
                        let block = &mut sub_data[block_start..block_start + block_size];
                        if block_size_half >= 2 {
                            // SAFETY: aes target feature enabled.
                            unsafe { butterfly_neon_block(block, twiddle, block_size_half) };
                        } else {
                            // Deepest layer: 1 pair per block, scalar.
                            let v = block[1];
                            let new_u = block[0] + v * twiddle;
                            block[0] = new_u;
                            block[1] = v + new_u;
                        }
                    }
                }
            });
    }

    /// Inverse additive NTT in place. Exact inverse of `forward_transform`.
    pub fn inverse_transform(&self, data: &mut [F128]) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        for layer in (0..log_d).rev() {
            let num_blocks = 1usize << layer;
            let block_size_half = 1usize << (log_d - layer - 1);
            for block in 0..num_blocks {
                let twiddle = self.twiddle(layer, block);
                let block_start = block << (log_d - layer);
                for idx0 in block_start..(block_start + block_size_half) {
                    let idx1 = idx0 | block_size_half;
                    // Inverse butterfly: v += u; u += v·twiddle.
                    let u = data[idx0];
                    let new_v = data[idx1] + u;
                    data[idx1] = new_v;
                    data[idx0] = u + new_v * twiddle;
                }
            }
        }
    }
}

/// Process rows `row_start..row_end` of a fused 3-layer (8-point) block.
///
/// # Safety
/// `block_ptr` points to `8 * eighth * num_ntts` writable `F128`, `live <= num_ntts`,
/// `row_start <= row_end <= eighth`, and concurrent calls own disjoint row ranges.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
))]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn butterfly_fused_3layer_tile(
    block_ptr: *mut F128,
    eighth: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    t0: F128,
    t1: &[F128; 2],
    t2: &[F128; 4],
) {
    // SAFETY: forwarded caller contract.
    unsafe {
        butterfly_fused_3layer_rows_tile(
            block_ptr, eighth, num_ntts, live, row_start, row_end, t0, t1, t2,
        );
    }
}

/// Process rows `row_start..row_end` of a fused 2-layer (4-point) block.
///
/// # Safety
/// `block_ptr` points to `4 * quarter * num_ntts` writable `F128`, `live <= num_ntts`,
/// `row_start <= row_end <= quarter`, and concurrent calls own disjoint row ranges.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
))]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn butterfly_fused_2layer_tile(
    block_ptr: *mut F128,
    quarter: usize,
    num_ntts: usize,
    live: usize,
    row_start: usize,
    row_end: usize,
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
) {
    let stride = quarter * num_ntts;
    let zero_block = t_outer == F128::ZERO && t_inner_a == F128::ZERO;
    for r in row_start..row_end {
        let o = r * num_ntts;
        // SAFETY: the 4 row slices at `o + k * stride` (`k in 0..4`) are
        // pairwise disjoint because `live <= num_ntts <= stride`.
        unsafe {
            fused_2layer_row_op(
                core::slice::from_raw_parts_mut(block_ptr.add(o), live),
                core::slice::from_raw_parts_mut(block_ptr.add(o + stride), live),
                core::slice::from_raw_parts_mut(block_ptr.add(o + 2 * stride), live),
                core::slice::from_raw_parts_mut(block_ptr.add(o + 3 * stride), live),
                t_outer,
                t_inner_a,
                t_inner_b,
                zero_block,
            );
        }
    }
}

/// One quarter-row of the fused 2-layer butterfly, with the zero-twiddle
/// short-circuit for outer block 0 (`t_outer = t_inner_a = 0`). On AVX2+VPCLMULQDQ
/// `butterfly_fused_2layer` handles the zero-block path directly in SIMD in one pass.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn fused_2layer_row_op(
    row_a: &mut [F128],
    row_b: &mut [F128],
    row_c: &mut [F128],
    row_d: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
    zero_block: bool,
) {
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    )))]
    if zero_block {
        for lane in 0..row_a.len() {
            let a = row_a[lane];
            let b = row_b[lane];
            row_c[lane] += a;
            row_d[lane] += b;
            row_b[lane] = b + a;
        }
        butterfly_row_pair(row_c, row_d, t_inner_b);
        return;
    }
    let _ = zero_block;
    butterfly_fused_2layer(row_a, row_b, row_c, row_d, t_outer, t_inner_a, t_inner_b);
}

/// Forced-serial fused 2-layer butterfly for use inside the deep pass's
/// per-sub-group workers.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
))]
fn butterfly_interleaved_fused_2layer_serial(
    block: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
    quarter: usize,
    num_ntts: usize,
    live: usize,
) {
    let stride = quarter * num_ntts;
    debug_assert_eq!(block.len(), 4 * stride);
    let zero_block = t_outer == F128::ZERO && t_inner_a == F128::ZERO;
    let (top_half, bot_half) = block.split_at_mut(2 * stride);
    let (q1, q2) = top_half.split_at_mut(stride);
    let (q3, q4) = bot_half.split_at_mut(stride);
    for r in 0..quarter {
        let off = r * num_ntts;
        let (q1r, _) = q1[off..].split_at_mut(num_ntts);
        let (q2r, _) = q2[off..].split_at_mut(num_ntts);
        let (q3r, _) = q3[off..].split_at_mut(num_ntts);
        let (q4r, _) = q4[off..].split_at_mut(num_ntts);
        fused_2layer_row_op(
            &mut q1r[..live],
            &mut q2r[..live],
            &mut q3r[..live],
            &mut q4r[..live],
            t_outer,
            t_inner_a,
            t_inner_b,
            zero_block,
        );
    }
}

/// L1-tiled lane-major transpose + replication into `codeword` (used as the
/// fallback when the fused lane-major top pass cannot apply, and by
/// [`crate::pcs::commit::replicate_lane_major_fill`]).
///
/// Inner sub-tiles of `SUB_POS = 16` positions keep the transposed output slice
/// (`16 * t * 16 B <= 16 KiB`) L1D-resident while avoiding L1/L2 write thrashing.
pub(crate) fn replicate_lane_major_tiled(codeword: &mut [F128], q: &[F128], t: usize, d: usize) {
    use rayon::prelude::ParallelSlice;
    let msg_len = t * d;
    debug_assert!(codeword.len().is_multiple_of(msg_len));
    let threads = rayon::current_num_threads().max(1);
    let tile = (d / (4 * threads)).clamp(16, 256);
    const SUB_POS: usize = 16;
    let (first, rest) = codeword.split_at_mut(msg_len);
    first
        .par_chunks_mut(tile * t)
        .enumerate()
        .for_each(|(tile_idx, out)| {
            let p0 = tile_idx * tile;
            let n = tile.min(d - p0);
            let mut sp = 0;
            while sp < n {
                let sn = SUB_POS.min(n - sp);
                let out_sub = &mut out[sp * t..(sp + sn) * t];
                for lane in 0..t {
                    let src = &q[lane * d + p0 + sp..lane * d + p0 + sp + sn];
                    for (p, &v) in src.iter().enumerate() {
                        out_sub[p * t + lane] = v;
                    }
                }
                sp += sn;
            }
        });
    let first = &*first;
    const COPY_CHUNK: usize = 1 << 16;
    rest.par_chunks_mut(msg_len).for_each(|rep| {
        rep.par_chunks_mut(COPY_CHUNK)
            .zip(first.par_chunks(COPY_CHUNK))
            .for_each(|(dst, src)| dst.copy_from_slice(src));
    });
}

/// Fused 2-layer butterfly sourcing its input rows from `src` instead of from
/// `block`'s prior contents (which may be arbitrary/uninit).
fn butterfly_interleaved_fused_2layer_par_rows_from_src(
    block: &mut [F128],
    src: &[F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
    quarter: usize,
    num_ntts: usize,
) {
    use rayon::prelude::{
        IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut,
    };
    const PARALLEL_ROW_THRESHOLD: usize = 256;
    let stride = quarter * num_ntts;
    debug_assert_eq!(block.len(), 4 * stride);
    debug_assert_eq!(src.len(), 4 * stride);

    let zero_block = t_outer == F128::ZERO && t_inner_a == F128::ZERO;
    let do_one = |dst: [&mut [F128]; 4], srcs: [&[F128]; 4]| {
        let [row_a, row_b, row_c, row_d] = dst;
        row_a.copy_from_slice(srcs[0]);
        row_b.copy_from_slice(srcs[1]);
        row_c.copy_from_slice(srcs[2]);
        row_d.copy_from_slice(srcs[3]);
        fused_2layer_row_op(
            row_a, row_b, row_c, row_d, t_outer, t_inner_a, t_inner_b, zero_block,
        );
    };

    let (top_half, bot_half) = block.split_at_mut(2 * stride);
    let (q1, q2) = top_half.split_at_mut(stride);
    let (q3, q4) = bot_half.split_at_mut(stride);
    let (s12, s34) = src.split_at(2 * stride);
    let (s1, s2) = s12.split_at(stride);
    let (s3, s4) = s34.split_at(stride);

    if quarter < PARALLEL_ROW_THRESHOLD {
        for r in 0..quarter {
            let off = r * num_ntts;
            let (q1r, _) = q1[off..].split_at_mut(num_ntts);
            let (q2r, _) = q2[off..].split_at_mut(num_ntts);
            let (q3r, _) = q3[off..].split_at_mut(num_ntts);
            let (q4r, _) = q4[off..].split_at_mut(num_ntts);
            do_one(
                [q1r, q2r, q3r, q4r],
                [
                    &s1[off..off + num_ntts],
                    &s2[off..off + num_ntts],
                    &s3[off..off + num_ntts],
                    &s4[off..off + num_ntts],
                ],
            );
        }
    } else {
        q1.par_chunks_mut(num_ntts)
            .zip(q2.par_chunks_mut(num_ntts))
            .zip(q3.par_chunks_mut(num_ntts))
            .zip(q4.par_chunks_mut(num_ntts))
            .zip(s1.par_chunks(num_ntts))
            .zip(s2.par_chunks(num_ntts))
            .zip(s3.par_chunks(num_ntts))
            .zip(s4.par_chunks(num_ntts))
            .for_each(|(((((((a, b), c), d), sa), sb), sc), sd)| {
                do_one([a, b, c, d], [sa, sb, sc, sd]);
            });
    }
}

/// Fill `data` with `data.len() / msg.len()` replicas of `msg` — the exact
/// post-copy-layer state of the RS encoding.
fn replicate_interleaved(data: &mut [F128], msg: &[F128]) {
    use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
    let msg_len = msg.len();
    debug_assert_eq!(data.len() % msg_len, 0);
    const COPY_CHUNK: usize = 1 << 16;
    if msg_len >= COPY_CHUNK {
        data.par_chunks_mut(COPY_CHUNK)
            .enumerate()
            .for_each(|(i, dst)| {
                let src_off = (i * COPY_CHUNK) % msg_len;
                dst.copy_from_slice(&msg[src_off..src_off + dst.len()]);
            });
    } else {
        for rep in data.chunks_mut(msg_len) {
            rep.copy_from_slice(msg);
        }
    }
}

/// `v · t` for a HALF-WIDTH twiddle (`t.hi == 0`, i.e. deg(t) ≤ 63) on aarch64.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
fn mul_small_twiddle(v: F128, t_lo: u64) -> F128 {
    unsafe {
        let d0 = vreinterpretq_u64_p128(vmull_p64(v.lo, t_lo));
        let d1 = vreinterpretq_u64_p128(vmull_p64(v.hi, t_lo));
        let r2 = vgetq_lane_u64::<1>(d1);
        let h = vreinterpretq_u64_p128(vmull_p64(r2, 0x87));
        F128 {
            lo: vgetq_lane_u64::<0>(d0) ^ vgetq_lane_u64::<0>(h),
            hi: vgetq_lane_u64::<1>(d0) ^ vgetq_lane_u64::<0>(d1) ^ vgetq_lane_u64::<1>(h),
        }
    }
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
))]
fn butterfly_interleaved_block(
    block: &mut [F128],
    twiddle: F128,
    block_size_half: usize,
    num_ntts: usize,
    live: usize,
) {
    let off_bot = block_size_half * num_ntts;
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    )))]
    if twiddle == F128::ZERO {
        for r in 0..block_size_half {
            let off_top = r * num_ntts;
            let off_bot_r = off_top + off_bot;
            for lane in 0..live {
                let u = block[off_top + lane];
                block[off_bot_r + lane] += u;
            }
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    if twiddle.hi == 0 {
        for r in 0..block_size_half {
            let off_top = r * num_ntts;
            let off_bot_r = off_top + off_bot;
            for lane in 0..live {
                let v = block[off_bot_r + lane];
                let new_u = block[off_top + lane] + mul_small_twiddle(v, twiddle.lo);
                block[off_top + lane] = new_u;
                block[off_bot_r + lane] = v + new_u;
            }
        }
        return;
    }
    let (top, bot) = block.split_at_mut(off_bot);
    for r in 0..block_size_half {
        let o = r * num_ntts;
        butterfly_row_pair(&mut top[o..o + live], &mut bot[o..o + live], twiddle);
    }
}

#[inline]
fn log2_pow2(n: usize) -> usize {
    assert!(
        n.is_power_of_two() && n > 0,
        "length must be a positive power of 2"
    );
    n.trailing_zeros() as usize
}

/// Ceil of `log2(n)` for any `n ≥ 1` (`ceil_log2(1) = 0`). Used only by the
/// cache-blocking heuristic for the interleaved transform, where `num_ntts`
/// may be a non-power-of-two integer lane count — rounding up makes an integer
/// `t` block exactly like the padded `2^ceil(log2 t)` power-of-two width.
#[inline]
fn ceil_log2(n: usize) -> usize {
    debug_assert!(n >= 1);
    n.next_power_of_two().trailing_zeros() as usize
}

#[cfg(test)]
mod tests {
    use crate::{
        ntt::additive_ntt_f128::{AdditiveNttF128, F128, log2_pow2, replicate_interleaved},
        test_rng::Rng,
    };

    fn rand_vec(rng: &mut Rng, n: usize) -> Vec<F128> {
        (0..n).map(|_| rng.f128()).collect()
    }

    #[test]
    fn forward_inverse_roundtrip() {
        let mut rng = Rng::new(0xAB1);
        for log_d in [1usize, 2, 3, 4, 6, 8] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, 1 << log_d);
            let mut v = original.clone();
            ntt.forward_transform(&mut v);
            ntt.inverse_transform(&mut v);
            assert_eq!(v, original, "roundtrip failed at log_d={log_d}");
        }
    }

    #[test]
    fn inverse_forward_roundtrip() {
        let mut rng = Rng::new(0xAB2);
        for log_d in [1usize, 2, 3, 4, 6, 8] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, 1 << log_d);
            let mut v = original.clone();
            ntt.inverse_transform(&mut v);
            ntt.forward_transform(&mut v);
            assert_eq!(
                v, original,
                "inverse∘forward roundtrip failed at log_d={log_d}"
            );
        }
    }

    #[test]
    fn forward_is_linear() {
        let mut rng = Rng::new(0xAB3);
        for log_d in [1usize, 2, 3, 5] {
            let ntt = AdditiveNttF128::standard(log_d);
            let n = 1 << log_d;
            let a = rand_vec(&mut rng, n);
            let b = rand_vec(&mut rng, n);
            let ab: Vec<F128> = a.iter().zip(&b).map(|(x, y)| *x + *y).collect();

            let mut fa = a.clone();
            ntt.forward_transform(&mut fa);
            let mut fb = b.clone();
            ntt.forward_transform(&mut fb);
            let mut fab = ab.clone();
            ntt.forward_transform(&mut fab);

            for i in 0..n {
                assert_eq!(
                    fa[i] + fb[i],
                    fab[i],
                    "linearity fails at i={i}, log_d={log_d}"
                );
            }
        }
    }

    #[test]
    fn ntt_of_zero_is_zero() {
        for log_d in [1usize, 2, 3, 6] {
            let ntt = AdditiveNttF128::standard(log_d);
            let mut v = vec![F128::ZERO; 1 << log_d];
            ntt.forward_transform(&mut v);
            assert!(v.iter().all(|&x| x == F128::ZERO));
        }
    }

    #[test]
    fn twiddle_at_layer_0_uses_full_basis_minus_one() {
        // At layer 0 (topmost forward butterfly), there's 1 block.
        // twiddle(0, 0) = 0 (no bits set in block index 0).
        let ntt = AdditiveNttF128::standard(4);
        assert_eq!(ntt.twiddle(0, 0), F128::ZERO);
    }

    /// At layer log_d - 1 (deepest, where FRI starts), pairs are adjacent.
    /// twiddle should match the "domain points" indexing.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    #[test]
    fn neon_matches_scalar() {
        let mut rng = Rng::new(0xBB1);
        for log_d in 1..=10 {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, 1 << log_d);
            let mut v_scalar = original.clone();
            ntt.forward_transform_scalar(&mut v_scalar);
            let mut v_neon = original.clone();
            ntt.forward_transform_neon(&mut v_neon);
            assert_eq!(
                v_neon, v_scalar,
                "NEON disagrees with scalar at log_d={log_d}"
            );
        }
    }

    #[test]
    fn interleaved_matches_per_lane() {
        let mut rng = Rng::new(0xCC1);
        // For several log_d and num_ntts, verify the interleaved transform
        // matches running the per-lane scalar transform on each sub-NTT.
        for log_d in [3usize, 4, 8] {
            for num_ntts in [1usize, 2, 4, 8] {
                let ntt = AdditiveNttF128::standard(log_d);
                let n_total = (1 << log_d) * num_ntts;
                let original = rand_vec(&mut rng, n_total);

                // Interleaved.
                let mut v_inter = original.clone();
                ntt.forward_transform_interleaved_scalar(&mut v_inter, num_ntts);

                // Reference: per-lane, gather + scalar transform + scatter.
                let mut v_ref = original.clone();
                for lane in 0..num_ntts {
                    let mut sub: Vec<F128> = (0..(1 << log_d))
                        .map(|pos| v_ref[pos * num_ntts + lane])
                        .collect();
                    ntt.forward_transform_scalar(&mut sub);
                    for pos in 0..(1 << log_d) {
                        v_ref[pos * num_ntts + lane] = sub[pos];
                    }
                }

                assert_eq!(
                    v_inter, v_ref,
                    "interleaved mismatch at log_d={log_d}, num_ntts={num_ntts}"
                );
            }
        }
    }

    // Runs on both SIMD backends so the x86 PCLMUL and aarch64 NEON parallel
    // paths are each validated against the scalar oracle. AVX-512 builds also
    // exercise the fused-4 top-layer kernel in the larger cases.
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq")
    ))]
    #[test]
    fn interleaved_parallel_matches_scalar() {
        let mut rng = Rng::new(0xCC2);
        for log_d in [4usize, 10, 14, 17, 19] {
            for &num_ntts in &[2usize, 8, 32] {
                let ntt = AdditiveNttF128::standard(log_d);
                let n_total = (1 << log_d) * num_ntts;
                let original = rand_vec(&mut rng, n_total);
                let mut v_scalar = original.clone();
                ntt.forward_transform_interleaved_scalar(&mut v_scalar, num_ntts);
                let mut v_par = original.clone();
                ntt.forward_transform_interleaved_parallel(&mut v_par, num_ntts);
                assert_eq!(
                    v_par, v_scalar,
                    "interleaved parallel mismatch at log_d={log_d}, num_ntts={num_ntts}"
                );
            }
        }
    }

    /// `from_message` (fused first pass reading the message directly) must
    /// equal replicate + `from_layer` on every shape: fused-eligible large
    /// shapes, fallback-tiny shapes, and both reps=2 and reps=4 blow-ups.
    /// Destination starts as garbage to prove every slot is written.
    #[test]
    fn from_message_matches_replicate_then_from_layer() {
        let mut rng = Rng::new(0xF1F1);
        for (log_msg_positions, num_ntts, reps) in [
            (16usize, 32usize, 4usize), // large: fused path (cache_n_top ≥ start+2)
            (16, 32, 2),                // large, reps=2
            (12, 8, 4),                 // mid: exercises the parallelism-floor regime
            (6, 4, 4),                  // tiny: fallback replicate path
            (10, 1, 2),                 // single-lane
        ] {
            let log_d = log_msg_positions + log2_pow2(reps);
            let ntt = AdditiveNttF128::standard(log_d);
            let msg = rand_vec(&mut rng, (1 << log_msg_positions) * num_ntts);
            let n_total = (1 << log_d) * num_ntts;

            let mut expect = rand_vec(&mut rng, n_total);
            replicate_interleaved(&mut expect, &msg);
            ntt.forward_transform_interleaved_from_layer(&mut expect, num_ntts, log2_pow2(reps));

            let mut got = rand_vec(&mut rng, n_total); // garbage start
            ntt.forward_transform_interleaved_from_message(&mut got, &msg, num_ntts);

            assert_eq!(
                got, expect,
                "from_message mismatch at log_msg={log_msg_positions}, num_ntts={num_ntts}, reps={reps}"
            );
        }
    }

    /// Oracle 2 (integer-lane encode correctness): the `t`-lane interleaved
    /// encode of a dense buffer `D` (SoA stride `t`) is byte-identical, per
    /// real lane, to the `2^k`-lane encode of the SAME data zero-padded in the
    /// lane dimension (SoA stride `2^k`, top lanes zero). Covers the scalar and
    /// the parallel/SIMD paths, and several non-power-of-two `t`.
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq")
    ))]
    #[test]
    fn interleaved_integer_lanes_match_padded() {
        let mut rng = Rng::new(0x1A6E_2026);
        for log_d in [4usize, 8, 12, 14] {
            let positions = 1usize << log_d;
            for &t in &[1usize, 3, 5, 7, 13, 46, 63] {
                let padded_lanes = t.next_power_of_two();
                let ntt = AdditiveNttF128::standard(log_d);

                // Dense t-lane buffer D[pos*t + lane].
                let dense = rand_vec(&mut rng, positions * t);
                // Zero-pad the lane dimension to `padded_lanes`.
                let mut padded = vec![F128::ZERO; positions * padded_lanes];
                for pos in 0..positions {
                    for lane in 0..t {
                        padded[pos * padded_lanes + lane] = dense[pos * t + lane];
                    }
                }

                // Encode both (parallel path — exercises the SIMD tail-lane
                // handling for non-power-of-two t).
                let mut enc_t = dense.clone();
                ntt.forward_transform_interleaved_parallel(&mut enc_t, t);
                let mut enc_padded = padded.clone();
                ntt.forward_transform_interleaved_parallel(&mut enc_padded, padded_lanes);

                for pos in 0..positions {
                    for lane in 0..t {
                        assert_eq!(
                            enc_t[pos * t + lane],
                            enc_padded[pos * padded_lanes + lane],
                            "lane {lane} pos {pos} diverged (log_d={log_d}, t={t})"
                        );
                    }
                }

                // The scalar path must agree with the parallel one too.
                let mut enc_t_scalar = dense.clone();
                ntt.forward_transform_interleaved_scalar(&mut enc_t_scalar, t);
                assert_eq!(enc_t_scalar, enc_t, "scalar vs parallel (t={t})");
            }
        }
    }

    /// The DEAD-LANE SKIP oracle: a buffer whose trailing lanes are zero,
    /// transformed with `live` bounded, is byte-identical to the full
    /// transform (zeros are butterfly fixed points). Sizes above and below
    /// the parallel thresholds; (24, 18) is the envelope internal's shape;
    /// live = 0 is the all-zero degenerate; a nonzero start layer is the
    /// commit path's replicate-fill entry.
    #[test]
    fn interleaved_live_skip_byte_identical() {
        let mut rng = Rng::new(0x11FE_5C1B);
        for log_d in [4usize, 8, 12, 14] {
            let positions = 1usize << log_d;
            for &(t, live) in &[(7usize, 4usize), (24, 18), (24, 23), (5, 0), (13, 13)] {
                let ntt = AdditiveNttF128::standard(log_d);
                let mut data = vec![F128::ZERO; positions * t];
                for pos in 0..positions {
                    for lane in 0..live {
                        data[pos * t + lane] = rng.f128();
                    }
                }
                let mut full = data.clone();
                ntt.forward_transform_interleaved(&mut full, t);
                let mut skip = data.clone();
                ntt.forward_transform_interleaved_live_from_layer(&mut skip, t, live, 0);
                assert_eq!(skip, full, "live skip (log_d={log_d}, t={t}, live={live})");
                // Both sides from the same nonzero start layer: the bounded
                // and full transforms must stay in lockstep there too.
                let mut full2 = data.clone();
                ntt.forward_transform_interleaved_from_layer(&mut full2, t, 2);
                let mut skip2 = data.clone();
                ntt.forward_transform_interleaved_live_from_layer(&mut skip2, t, live, 2);
                assert_eq!(
                    skip2, full2,
                    "live skip from layer 2 (log_d={log_d}, t={t}, live={live})"
                );
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    #[test]
    fn batched_matches_scalar() {
        let mut rng = Rng::new(0xBB4);
        // Include sizes above the TARGET_SUB_NTT_LOG threshold (17) so we
        // exercise the cache-blocked path.
        for log_d in [4usize, 8, 12, 17, 18, 19, 20] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, 1 << log_d);
            let mut v_scalar = original.clone();
            ntt.forward_transform_scalar(&mut v_scalar);
            let mut v_batched = original.clone();
            ntt.forward_transform_batched(&mut v_batched);
            assert_eq!(
                v_batched, v_scalar,
                "batched disagrees with scalar at log_d={log_d}"
            );
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    #[test]
    fn parallel_matches_scalar() {
        let mut rng = Rng::new(0xBB2);
        for log_d in [4usize, 8, 12, 15, 16] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, 1 << log_d);
            let mut v_scalar = original.clone();
            ntt.forward_transform_scalar(&mut v_scalar);
            let mut v_par = original.clone();
            ntt.forward_transform_parallel(&mut v_par);
            assert_eq!(
                v_par, v_scalar,
                "parallel disagrees with scalar at log_d={log_d}"
            );
        }
    }

    #[test]
    fn deepest_layer_twiddle_count() {
        let log_d = 4;
        let ntt = AdditiveNttF128::standard(log_d);
        // At layer log_d - 1 = 3, there are 2^3 = 8 blocks. twiddle(3, b) for b ∈ 0..8.
        for b in 0..8 {
            let _t = ntt.twiddle(log_d - 1, b);
        }
    }

    #[test]
    fn fused_4layer_row_matches_scalar_odd_and_even_lanes() {
        use crate::ntt::additive_ntt_f128::kernels::butterfly_fused_4layer_row;
        let mut rng = Rng::new(0x41A7_E400);
        for num_ntts in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32] {
            let sixteenth = 3;
            let orig = rand_vec(&mut rng, 16 * sixteenth * num_ntts);
            let tw: [F128; 15] = std::array::from_fn(|i| {
                if i == 0 {
                    F128::ZERO
                } else {
                    rng.f128()
                }
            });
            let mut got = orig.clone();
            let mut expect = orig.clone();
            for r in 0..sixteenth {
                // SAFETY: disjoint row groups inside `got`.
                unsafe {
                    butterfly_fused_4layer_row(got.as_mut_ptr(), sixteenth, num_ntts, r, &tw);
                }
                for lane in 0..num_ntts {
                    let mut v = [F128::ZERO; 16];
                    for i in 0..16 {
                        v[i] = expect[(i * sixteenth + r) * num_ntts + lane];
                    }
                    // 4 layers sequentially
                    for i in 0..8 {
                        let nu = v[i] + v[i + 8] * tw[0];
                        v[i + 8] += nu;
                        v[i] = nu;
                    }
                    for s in 0..2 {
                        for i in 0..4 {
                            let nu = v[8 * s + i] + v[8 * s + i + 4] * tw[1 + s];
                            v[8 * s + i + 4] += nu;
                            v[8 * s + i] = nu;
                        }
                    }
                    for s in 0..4 {
                        for i in 0..2 {
                            let nu = v[4 * s + i] + v[4 * s + i + 2] * tw[3 + s];
                            v[4 * s + i + 2] += nu;
                            v[4 * s + i] = nu;
                        }
                    }
                    for s in 0..8 {
                        let nu = v[2 * s] + v[2 * s + 1] * tw[7 + s];
                        v[2 * s + 1] += nu;
                        v[2 * s] = nu;
                    }
                    for i in 0..16 {
                        expect[(i * sixteenth + r) * num_ntts + lane] = v[i];
                    }
                }
            }
            assert_eq!(got, expect, "fused_4layer_row num_ntts={num_ntts}");
        }
    }

    #[test]
    fn from_lane_major_matches_scalar_reference() {
        let mut rng = Rng::new(0x1A6E_4444);
        for (log_dim, t, live, reps) in [
            (13usize, 58usize, 58usize, 2usize),
            (13, 61, 61, 2),
            (13, 61, 57, 2),
            (12, 63, 63, 4),
            (12, 64, 60, 2),
            (11, 5, 3, 2),
            (11, 7, 0, 2),
            (6, 13, 11, 4),
        ] {
            let d = 1usize << log_dim;
            let log_d = log_dim + log2_pow2(reps);
            let ntt = AdditiveNttF128::standard(log_d);
            let mut q = vec![F128::ZERO; t * d];
            for lane in 0..live {
                for p in 0..d {
                    q[lane * d + p] = rng.f128();
                }
            }

            let mut expect = vec![F128::ZERO; (1usize << log_d) * t];
            for p in 0..d {
                for lane in 0..t {
                    expect[p * t + lane] = q[lane * d + p];
                }
            }
            ntt.forward_transform_interleaved_scalar(&mut expect, t);

            let mut got = rand_vec(&mut rng, (1usize << log_d) * t);
            ntt.forward_transform_interleaved_from_lane_major_with(
                &mut got, &q, t, live, d, None,
            );
            assert_eq!(
                got, expect,
                "from_lane_major mismatch (log_dim={log_dim}, t={t}, live={live}, reps={reps})"
            );
        }
    }

    #[test]
    fn eval_positions_from_lane_major_matches_full_ntt() {
        let mut rng = Rng::new(0xE7A1_9051);
        for (log_dim, t, live, log_inv_rate) in [
            (2usize, 5usize, 3usize, 1usize),
            (3, 8, 7, 2),
            (4, 16, 11, 1),
            (5, 13, 13, 2),
            (6, 58, 58, 1),
            (9, 64, 58, 2),
            (13, 64, 58, 1),
            (14, 64, 58, 2),
        ] {
            let d = 1usize << log_dim;
            let reps = 1usize << log_inv_rate;
            let n_pos = d * reps;
            let log_d = log_dim + log_inv_rate;
            let ntt = AdditiveNttF128::standard(log_d);
            let mut q = vec![F128::ZERO; t * d];
            for lane in 0..live {
                for p in 0..d {
                    q[lane * d + p] = rng.f128();
                }
            }

            let mut full = vec![F128::ZERO; n_pos * t];
            ntt.forward_transform_interleaved_from_lane_major_with(&mut full, &q, t, live, d, None);

            // Unsorted queries with duplicates, boundary positions, and random samples.
            let mut queries = vec![n_pos - 1, 0, n_pos / 2, 0, n_pos - 1];
            for _ in 0..148 {
                queries.push((rng.next_u64() as usize) % n_pos);
            }
            let got = ntt.eval_positions_from_lane_major(
                &q,
                t,
                live,
                d,
                log_inv_rate,
                &queries,
            );
            assert_eq!(got.len(), queries.len());
            for (qi, &pos) in queries.iter().enumerate() {
                assert_eq!(
                    got[qi].as_slice(),
                    &full[pos * t..(pos + 1) * t],
                    "eval_positions mismatch (log_dim={log_dim}, t={t}, live={live}, r={log_inv_rate}, pos={pos})"
                );
            }
        }
    }

    #[test]
    fn eval_positions_from_lane_major_pruned_regimes_and_sparse_qs() {
        let mut rng = Rng::new(0x5A11_7140);

        // 1. Degenerate cases: empty queries, zero live lanes, and reps = 1 (log_inv_rate = 0).
        {
            let d = 1usize << 10;
            let ntt = AdditiveNttF128::standard(10);
            let q = rand_vec(&mut rng, 5 * d);
            assert!(ntt.eval_positions_from_lane_major(&q, 5, 3, d, 0, &[]).is_empty());
            let zero_rows = ntt.eval_positions_from_lane_major(&q, 5, 0, d, 0, &[0, 7, d - 1]);
            assert_eq!(zero_rows, vec![vec![F128::ZERO; 5]; 3]);

            let mut expect = vec![F128::ZERO; d * 5];
            for p in 0..d {
                for lane in 0..3 {
                    expect[p * 5 + lane] = q[lane * d + p];
                }
            }
            ntt.forward_transform_interleaved_scalar(&mut expect, 5);
            let qs = [d - 1, 3, 511, 3, 0];
            let got = ntt.eval_positions_from_lane_major(&q, 5, 3, d, 0, &qs);
            for (qi, &pos) in qs.iter().enumerate() {
                assert_eq!(got[qi].as_slice(), &expect[pos * 5..(pos + 1) * 5]);
            }
        }

        // 2. Large c0 >= 16 regimes:
        //    - c0 = 16, r = 3 (reps = 8, n_pos = 2^19, top12 nr = 4) with sparse & dense >256 d8 queries
        //    - c0 = 19, r = 3 (reps = 8, n_pos = 2^22, top12 nr = 8) with odd live < t
        for (log_dim, t, live, log_inv_rate, n_queries) in [
            (16usize, 7usize, 5usize, 3usize, 1usize),   // single sparse query in top12 (nr=4)
            (16, 13, 11, 3, 400),                        // >256 active d8 blocks -> top8 fallback
            (17, 17, 13, 2, 148),                        // top12 (sub_d=32, nr=4)
            (19, 11, 9, 3, 148),                         // top12 (sub_d=128, nr=8), odd live=9
        ] {
            let d = 1usize << log_dim;
            let reps = 1usize << log_inv_rate;
            let n_pos = d * reps;
            let log_d = log_dim + log_inv_rate;
            let ntt = AdditiveNttF128::standard(log_d);
            let mut q = vec![F128::ZERO; t * d];
            for lane in 0..live {
                for p in 0..d {
                    q[lane * d + p] = rng.f128();
                }
            }

            let mut full = vec![F128::ZERO; n_pos * t];
            ntt.forward_transform_interleaved_from_lane_major_with(&mut full, &q, t, live, d, None);

            let queries: Vec<usize> = if n_queries == 1 {
                vec![(n_pos / 3) | 7]
            } else if n_queries == 400 {
                // Force >256 distinct d8 blocks across reps * 256 blocks.
                let step_d8 = d >> 8;
                (0..400)
                    .map(|i| ((i * 5 + 3) % (reps * 256)) * step_d8 + (i % step_d8))
                    .collect()
            } else {
                let mut qs = vec![n_pos - 1, 0, d + 17, n_pos / 2, 0];
                for _ in 0..n_queries {
                    qs.push((rng.next_u64() as usize) % n_pos);
                }
                qs
            };

            let got = ntt.eval_positions_from_lane_major(
                &q,
                t,
                live,
                d,
                log_inv_rate,
                &queries,
            );
            assert_eq!(got.len(), queries.len());
            for (qi, &pos) in queries.iter().enumerate() {
                assert_eq!(
                    got[qi].as_slice(),
                    &full[pos * t..(pos + 1) * t],
                    "pruned eval_positions mismatch (log_dim={log_dim}, t={t}, live={live}, r={log_inv_rate}, pos={pos})"
                );
            }
        }
    }
}
