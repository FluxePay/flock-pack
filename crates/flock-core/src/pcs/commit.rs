//! PCS commit phase: pack → RS encode (additive NTT) → Merkle root.
//!
//! Uses [`AdditiveNttF128`], the binius-style LCH NTT with neighbors-last
//! pairing. The commit produces a non-systematic RS codeword (treating the
//! packed witness as novel-basis coefficients, zero-padded to the larger
//! domain, then forward-NTT'd).
//!
//! ## Layout
//!
//! With parameters `(m, log_inv_rate)`:
//! - `log_msg_len = m − LOG_PACKING` (= log2 of packed witness length)
//! - `k_code      = log_msg_len + log_inv_rate` (= log2 of codeword length)
//!
//! The codeword is a flat sequence of `2^k_code` F_{2^128} elements. Each
//! Merkle leaf is **one** F_{2^128} element = 16 bytes.

use core::{mem::size_of, slice::from_raw_parts};
use std::{env::var_os, mem::take, ptr::write_bytes, thread::scope};

use merkle::{cap_layer, merkle_tree};
use rayon::{
    current_num_threads,
    prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut},
};
use serde::{Deserialize, Serialize};

use crate::{
    alloc_maybe_uninit_vec, assume_init_vec,
    element_r1cs::Grinding,
    field::F128,
    lincheck::LincheckGrinding,
    matrix_fold::FoldGrinding,
    merkle::{self, Hash, HashKind},
    ntt::AdditiveNttF128,
    pcs::{
        OpeningGrinding,
        ligerito::{
            LigeritoProfile, ProverConfig, VerifierConfig, prover_config_for, udr_queries,
            verifier_config_for,
        },
        pack::LOG_PACKING,
        stratified::LevelSchedule,
    },
    product_gkr::BatchedGrinding,
    scratch::{SlabBuf, give_f128, give_hash, slab_take_f128, take_f128, take_hash, try_take_f128},
    zerocheck::ZerocheckGrinding,
};

/// PCS configuration. Polynomial-basis subspace `{1, x, x², …}` for the NTT.
///
/// Interleaved RS: the packed witness is split into `2^log_batch_size`
/// independent sub-NTTs of size `2^log_dim` each. Each Merkle leaf holds one
/// codeword position across all `2^log_batch_size` lanes
/// (`2^log_batch_size · 16` bytes per leaf). This trades leaf-call SHA-256
/// overhead (was 16 B leaves, now 512 B leaves at default `log_batch_size=5`)
/// for much fewer Merkle nodes and better scaling to large `m`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcsParams {
    pub m: usize,
    pub log_inv_rate: usize,
    /// Number of parallel sub-NTTs = `2^log_batch_size`. Default 5 (= 32 lanes).
    pub log_batch_size: usize,
    /// Ligerito parameter profile (fast/slim/secure). Selects which embedded
    /// security config (queries, OOD samples, grinding schedule) drives the
    /// PCS opening; must agree with `log_inv_rate`
    /// (`profile.log_inv_rate() == log_inv_rate`). Defaults to `Fast`.
    #[serde(default)]
    pub profile: LigeritoProfile,
    /// **Integer-lane commit** (optional). `None` (the default) commits the
    /// full `2^log_batch_size` interleaved lanes — today's power-of-two
    /// scheme. `Some(t)` with `1 ≤ t ≤ 2^log_batch_size` commits exactly `t`
    /// integer lanes, each of size `2^log_dim`, so the committed message is
    /// `t · 2^log_dim ≤ 2^(m−7)` F_{2^128} words — eliminating the encode +
    /// Merkle work of the `2^log_batch_size − t` zero lanes. The per-lane
    /// codeword length (`n_positions = 2^k_code`, hence `n_leaves`) is
    /// UNCHANGED; only the leaf width (`t` F128 = `t·16` bytes) and the total
    /// codeword length shrink. When `t == 2^log_batch_size` the commit is
    /// byte-identical to `None` (`num_ntts` and every derived quantity
    /// coincide). The Ligerito `initial_k` stays `log_batch_size`; lanes
    /// `[t, 2^log_batch_size)` are definitionally zero on the opening side.
    #[serde(default)]
    pub num_lanes: Option<usize>,
    /// Hash backing the Merkle commitment. Defaults to SHA-256, so params
    /// serialized before this option existed deserialize unchanged.
    ///
    /// The verifier must be given the same value the prover committed under —
    /// it is carried in [`Commitment`] alongside the root for exactly that
    /// reason.
    #[serde(default)]
    pub merkle_hash: HashKind,
}

impl PcsParams {
    /// Grinding policy for the Boolean zerocheck PIOP.
    ///
    /// `Fast`, `Slim`, and `Secure` enable strict 128-bit work-normalized
    /// grinding for this challenge family. The `*100`
    /// compatibility profiles retain the historical transcript shape.
    /// Boolean, element, and PCS-transport policies are selected independently
    /// because they protect Fiat--Shamir challenges with different degree
    /// bounds. Ligerito derives its own schedule from the selected profile.
    pub fn zerocheck_grinding(&self) -> ZerocheckGrinding {
        match self.profile {
            LigeritoProfile::Fast
            | LigeritoProfile::FastAffine
            | LigeritoProfile::Slim
            | LigeritoProfile::SlimAffine
            | LigeritoProfile::Secure => ZerocheckGrinding::per_challenge_128(),
            LigeritoProfile::Fast100 | LigeritoProfile::Slim100 => ZerocheckGrinding::disabled(),
        }
    }

    /// Grinding policy for the Boolean lincheck PIOP.
    ///
    /// Kept separate from [`Self::zerocheck_grinding`] because the two
    /// protocols have different challenge degrees and therefore different
    /// schedules. `Fast`, `Slim`, and `Secure` enable both; the `*100`
    /// profiles retain their legacy transcript shape.
    pub fn lincheck_grinding(&self) -> LincheckGrinding {
        match self.profile {
            LigeritoProfile::Fast
            | LigeritoProfile::FastAffine
            | LigeritoProfile::Slim
            | LigeritoProfile::SlimAffine
            | LigeritoProfile::Secure => LincheckGrinding::per_challenge_128(),
            LigeritoProfile::Fast100 | LigeritoProfile::Slim100 => LincheckGrinding::disabled(),
        }
    }

    /// Grinding policy for the large-field element/dense PIOP.
    pub fn element_grinding(&self) -> Grinding {
        match self.profile {
            LigeritoProfile::Fast
            | LigeritoProfile::FastAffine
            | LigeritoProfile::Slim
            | LigeritoProfile::SlimAffine
            | LigeritoProfile::Secure => Grinding::per_challenge_128(),
            LigeritoProfile::Fast100 | LigeritoProfile::Slim100 => Grinding::disabled(),
        }
    }

    /// Grinding policy for the ring-switch / merged-jagged PCS transport.
    ///
    /// This is deliberately separate from Ligerito's own query and fold
    /// policy: the challenges here are sampled before the recursive PCS is
    /// entered, and their algebraic degrees come from the ring-switch and
    /// jagged reductions rather than the proximity protocol.
    pub fn opening_grinding(&self) -> OpeningGrinding {
        match self.profile {
            LigeritoProfile::Fast
            | LigeritoProfile::FastAffine
            | LigeritoProfile::Slim
            | LigeritoProfile::SlimAffine
            | LigeritoProfile::Secure => OpeningGrinding::per_challenge_128(),
            LigeritoProfile::Fast100 | LigeritoProfile::Slim100 => OpeningGrinding::disabled(),
        }
    }

    /// Grinding policy for the circuit-wiring Product-GKR permutation check.
    pub fn product_gkr_grinding(&self) -> BatchedGrinding {
        match self.profile {
            LigeritoProfile::Fast
            | LigeritoProfile::FastAffine
            | LigeritoProfile::Slim
            | LigeritoProfile::SlimAffine
            | LigeritoProfile::Secure => BatchedGrinding::per_challenge_128(),
            LigeritoProfile::Fast100 | LigeritoProfile::Slim100 => BatchedGrinding::disabled(),
        }
    }

    /// Grinding policy for recursive dense/sigma/jagged accumulation folds.
    pub fn matrix_fold_grinding(&self) -> FoldGrinding {
        match self.profile {
            LigeritoProfile::Fast
            | LigeritoProfile::FastAffine
            | LigeritoProfile::Slim
            | LigeritoProfile::SlimAffine
            | LigeritoProfile::Secure => FoldGrinding::per_challenge_128(),
            LigeritoProfile::Fast100 | LigeritoProfile::Slim100 => FoldGrinding::disabled(),
        }
    }

    /// Total log message length (= log2 packed witness length).
    pub fn log_msg_len(&self) -> usize {
        self.m - LOG_PACKING
    }
    /// Per-sub-NTT log dimension (= number of "position" coords).
    pub fn log_dim(&self) -> usize {
        self.log_msg_len() - self.log_batch_size
    }
    /// Codeword size (log) per sub-NTT.
    pub fn k_code(&self) -> usize {
        self.log_dim() + self.log_inv_rate
    }
    /// Number of Merkle leaves (= per-sub-NTT codeword length).
    pub fn n_positions(&self) -> usize {
        1usize << self.k_code()
    }
    /// Number of interleaved lanes actually committed: `num_lanes` when set
    /// (integer-lane commit), else `2^log_batch_size` (the full power-of-two
    /// scheme). Always in `[1, 2^log_batch_size]`.
    pub fn num_ntts(&self) -> usize {
        self.num_lanes.unwrap_or(1usize << self.log_batch_size)
    }
    /// Committed message length in F_{2^128} words = `num_ntts() · 2^log_dim`.
    /// Equals `2^log_msg_len` on the power-of-two path (`num_lanes == None`).
    pub fn msg_len_f128(&self) -> usize {
        self.num_ntts() << self.log_dim()
    }
    /// Total codeword length in F_{2^128} elements
    /// (= `n_positions() * num_ntts()`).
    pub fn codeword_len_f128(&self) -> usize {
        self.n_positions() * self.num_ntts()
    }
    /// Number of initial-tree Merkle leaves = per-lane codeword length
    /// `2^k_code` (= `n_positions()`). UNCHANGED by the integer-lane commit —
    /// only the leaf WIDTH shrinks, not the leaf count.
    pub fn n_leaves(&self) -> usize {
        self.n_positions()
    }
    /// Merkle leaf size in bytes = `num_ntts() * 16`.
    pub fn leaf_size_bytes(&self) -> usize {
        self.num_ntts() * size_of::<F128>()
    }

    /// Ligerito prover config for these params.
    ///
    /// Prefer this over calling [`ligerito::prover_config_for`] directly: the
    /// embedded security config carries its own `hash` field, but the Merkle
    /// hash the opening must use is the one the *commitment* was built under.
    /// This stamps `self.merkle_hash` over it, so the L0 tree and every
    /// recursive level cannot end up on different hashes.
    ///
    /// [`ligerito::prover_config_for`]: crate::pcs::ligerito::prover_config_for
    pub fn ligerito_prover_config(&self) -> Result<ProverConfig, String> {
        let mut cfg = prover_config_for(self.log_msg_len(), self.log_batch_size, self.profile)?;
        cfg.merkle_hash = self.merkle_hash;
        Ok(cfg)
    }

    /// Verifier-side counterpart to [`Self::ligerito_prover_config`], stamped
    /// with the same Merkle hash for the same reason.
    pub fn ligerito_verifier_config(&self) -> Result<VerifierConfig, String> {
        let mut cfg = verifier_config_for(self.log_msg_len(), self.log_batch_size, self.profile)?;
        cfg.merkle_hash = self.merkle_hash;
        Ok(cfg)
    }

    /// Cap depth of the L0 commitment tree — the opener config's own rule
    /// ([`ligerito::ProverConfig::level_zero_cap_depth`]): the stratified schedule's
    /// cap when the config opts in, else the legacy `min(⌈log2 q₀⌉,
    /// k_code)`. The `udr_queries` fallback mirrors the opener's config
    /// fallback, so commit-time cap sizing always agrees with the opener.
    pub fn level_zero_cap_depth(&self) -> usize {
        match self.ligerito_prover_config() {
            Ok(cfg) => cfg.level_zero_cap_depth(),
            // The fallback mirrors `default_config`, which is stratified
            // since the flip: the schedule of the udr count.
            Err(_) => {
                LevelSchedule::decompose(udr_queries(self.log_inv_rate), self.k_code()).cap_depth()
            }
        }
    }

    fn validate(&self) {
        assert!(
            self.m >= LOG_PACKING + self.log_batch_size,
            "m={} too small (need m ≥ LOG_PACKING + log_batch_size = {})",
            self.m,
            LOG_PACKING + self.log_batch_size,
        );
        assert!(
            self.log_inv_rate >= 1,
            "log_inv_rate must be ≥ 1 for a non-trivial RS code",
        );
        if let Some(t) = self.num_lanes {
            assert!(
                t >= 1 && t <= (1usize << self.log_batch_size),
                "num_lanes={t} out of range [1, 2^log_batch_size={}]",
                1usize << self.log_batch_size,
            );
        }
    }
}

/// Public commitment (Merkle CAP + params). The cap is the `2^c` tree nodes
/// at depth `c = params.level_zero_cap_depth()` below the root — the commitment IS
/// the cap; there is no root (a 32-byte id, if ever needed externally, is
/// just a hash of the cap and lives outside the protocol). Openings
/// authenticate leaf → cap node in `k_code − c` siblings.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Commitment {
    pub cap: Vec<Hash>,
    pub params: PcsParams,
}

/// Prover-side state retained after commit for use in the opening phase.
///
/// **The packed witness is NOT stored here.** The caller is responsible for
/// retaining its own copy of the packed witness across commit + open. This
/// avoids ~4 GB of duplication at large `m`, dropping peak commit memory by
/// a factor of ~1.5 (e.g. at m=35: 13 GB → 9 GB).
pub struct ProverData {
    pub codeword: Vec<F128>,
    pub merkle_tree: Vec<Hash>,
}

// Recycle the codeword buffer (the prover's largest single allocation —
// 128 MB at m = 29) through the scratch pool instead of unmapping it.
impl Drop for ProverData {
    fn drop(&mut self) {
        give_f128(take(&mut self.codeword));
        give_hash(take(&mut self.merkle_tree));
    }
}

/// Commit to a witness in **F_{2^128}-packed** form (polynomial basis: bit
/// `r` of `z_packed[i]` = logical bit `i·128 + r`).
///
/// Uses **interleaved RS encoding**: `num_ntts = 2^log_batch_size` independent
/// sub-NTTs share the same domain and twiddles, processed via the SoA
/// interleaved transform. The codeword is stored position-major SoA
/// (`codeword[pos · num_ntts + lane]`); each Merkle leaf is one position =
/// `num_ntts` F_{2^128} = `num_ntts · 16` bytes.
///
/// **Takes the witness by reference**. The returned [`ProverData`] does NOT
/// retain a copy of the packed witness — the caller is responsible for
/// keeping its own copy across commit + open. This frees ~4 GB during the
/// NTT/Merkle phase at large `m`.
///
/// `z_packed.len()` must equal `2^(m - LOG_PACKING) = 2^(m - 7)`.
pub fn commit(z_packed: &[F128], params: &PcsParams) -> (Commitment, ProverData) {
    params.validate();
    assert_eq!(z_packed.len(), params.msg_len_f128());

    let num_ntts = params.num_ntts();
    let n_positions = params.n_positions();
    let codeword_len = n_positions * num_ntts;

    // ---- Codeword buffer (SoA): codeword[pos * num_ntts + lane].
    // Copy first 2^log_msg_len positions from packed witness; zero-pad the rest.
    //
    // At large m the codeword buffer is huge (128 MB at m=29, 512 MB at m=31).
    // `vec![F128::ZERO; n]` would eagerly zero all 128 MB upfront, then
    // immediately overwrite the lower half with `z_packed` — half the zero-fill
    // is wasted. Instead allocate uninit, write each half exactly once: copy
    // `z_packed` into the lower half, and zero-fill JUST the upper half (the
    // RS-encoding zero coefficients that the NTT's first-layer butterfly will
    // read). Saves ~64 MB of memory writes at m=29 (~9 ms).
    let codeword = take_f128(codeword_len);
    commit_into(z_packed, params, codeword)
}

/// Like [`commit`], but reuses a caller-provided codeword buffer instead of
/// allocating its own. The buffer must have length `codeword_len`; its
/// CONTENTS may be arbitrary (uninit/stale) — every slot is written here:
/// `z_packed` is replicated into all `2^log_inv_rate` sub-blocks (the exact
/// state after the first `log_inv_rate` NTT layers on `[z, 0, …, 0]`), in
/// parallel. Buffers from [`prefault_codeword_during`] or the scratch pool
/// are already resident, so no write faults.
pub fn commit_into(
    z_packed: &[F128],
    params: &PcsParams,
    codeword: Vec<F128>,
) -> (Commitment, ProverData) {
    params.validate();
    assert_eq!(z_packed.len(), params.msg_len_f128());
    let codeword_len = params.n_positions() * params.num_ntts();
    assert_eq!(
        codeword.len(),
        codeword_len,
        "commit_into: prebuilt codeword buffer has wrong length"
    );

    if leaf_pipeline_enabled(params) {
        return commit_into_pipelined(z_packed, params, codeword);
    }
    let codeword = commit_encode_into(z_packed, params, codeword);
    commit_merkle(codeword, params)
}

/// [`commit_lane_major`] helper above; keep `commit_into_pipelined` next.

/// Stage 1 of the staged commit: replicate-fill + NTT, returning the encoded
/// codeword (Merkle via [`commit_merkle`]).
pub fn commit_encode_into(
    z_packed: &[F128],
    params: &PcsParams,
    mut codeword: Vec<F128>,
) -> Vec<F128> {
    params.validate();
    assert_eq!(z_packed.len(), params.msg_len_f128());
    let codeword_len = params.n_positions() * params.num_ntts();
    assert_eq!(codeword.len(), codeword_len);
    // RS encoding of [z, 0, …, 0] starts with `log_inv_rate` butterfly layers
    // whose bottom inputs are all zero — each is a pure copy, so after those
    // layers the buffer holds 2^log_inv_rate replicas of z. Write that state
    // directly (replicating z costs the same writes as the zero-fill it
    // replaces) and start the NTT at layer `log_inv_rate`, skipping those
    // layers' full-buffer reads and multiplies.
    let t_fill = std::time::Instant::now();
    replicate_message_fill(&mut codeword, z_packed);
    if std::env::var_os("FLOCK_COMMIT_TIMING").is_some() {
        eprintln!(
            "[commit-timing] replicate-fill: {:.2} ms",
            t_fill.elapsed().as_secs_f64() * 1e3
        );
    }
    commit_encode_finish(codeword, params.num_ntts(), params)
}

/// [`commit_encode_into`] with a pool/fresh buffer.
pub fn commit_encode(z_packed: &[F128], params: &PcsParams) -> Vec<F128> {
    params.validate();
    assert_eq!(z_packed.len(), params.msg_len_f128());
    let codeword = crate::scratch::take_f128(params.n_positions() * params.num_ntts());
    commit_encode_into(z_packed, params, codeword)
}

/// Whether the streaming (pipelined-leaf) commit applies: BLAKE3 leaves, a
/// codeword big enough to have a deep-pass split worth pipelining, and a
/// parallel pool. Shape-only — certified by two-binary A/B, no env switch.
pub fn commit_leaf_pipeline_shape(params: &PcsParams) -> bool {
    params.merkle_hash == crate::merkle::HashKind::Blake3
        && params.num_ntts().is_power_of_two() // integer lanes go lane-major
        && params.n_positions() * params.num_ntts() >= (1 << 22) // >= 64 MB
}

fn leaf_pipeline_enabled(params: &PcsParams) -> bool {
    commit_leaf_pipeline_shape(params) && rayon::current_num_threads() > 1
}

/// Streaming commit (challenge-tree architecture): the deep NTT pass
/// publishes each finished sub-group as ~1-MiB leaf jobs into a small
/// bounded queue drained by utility-QoS helper threads — on Apple Silicon
/// the scheduler runs those on the efficiency cores, so leaf hashing (plus
/// each job's aligned local parent subtree, hashed while its lines are hot)
/// rides BESIDE the P-core transform instead of costing a serial Merkle
/// stage after it. A full queue makes the publisher hash inline, bounding
/// the unhashed window without ever blocking the NTT. Tree and root are
/// bit-identical to the staged path (same leaves, same shape).
fn commit_into_pipelined(
    z_packed: &[F128],
    params: &PcsParams,
    mut codeword: Vec<F128>,
) -> (Commitment, ProverData) {
    use crate::merkle;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{TrySendError, sync_channel};
    let timing = std::env::var_os("FLOCK_COMMIT_TIMING").is_some();

    let num_ntts = params.num_ntts();
    let n_leaves = params.n_leaves();
    let leaf_size = params.leaf_size_bytes();
    debug_assert_eq!(leaf_size, num_ntts * core::mem::size_of::<F128>());
    // ~1 MiB of leaves per job at the production 1 KB leaf: big enough to
    // amortize dispatch, small enough that only a few MB of finished
    // codeword ever awaits hashing. A job never spans two NTT sub-groups,
    // and the deep pass's sub-groups shrink with the pool size (down to
    // `MIN_SUB_LOG` rows), so a job can be SMALLER than this cap: each job
    // hashes exactly `log2(len)` local parent levels, and the tree is
    // finished from the shallowest level any job reached.
    let job_leaves = (1usize << 10).min(n_leaves);
    let mut tree: Vec<Hash> = take_hash(2 * n_leaves - 1);
    let min_local_levels = AtomicUsize::new(usize::MAX);

    let t_ntt = std::time::Instant::now();
    {
        let kind = params.merkle_hash;
        let cw_ptr = codeword.as_mut_ptr() as usize;
        let tree_ptr = tree.as_mut_ptr() as usize;
        // Jobs are (leaf_start, leaf_len), aligned to `job_leaves`. SAFETY
        // (all raw access below): the NTT publishes a job only after the
        // corresponding codeword range is finalized and never written again;
        // job leaf ranges are pairwise disjoint and cover the tree's leaf
        // level exactly once, and each job's local parent subtree writes are
        // confined to its aligned range at every level. The channel
        // synchronizes the publisher's writes with the helper's reads.
        let hash_job = |(leaf_start, leaf_len): (usize, usize)| unsafe {
            let bytes = core::slice::from_raw_parts(
                (cw_ptr as *const F128).add(leaf_start * num_ntts) as *const u8,
                leaf_len * leaf_size,
            );
            let outs =
                core::slice::from_raw_parts_mut((tree_ptr as *mut Hash).add(leaf_start), leaf_len);
            merkle::hash_leaves_serial(bytes, leaf_size, outs, kind);
            // Aligned power-of-two jobs are what make each local subtree
            // self-contained; any other shape would leave parent slots of
            // the uninitialized tree buffer unwritten.
            assert!(
                leaf_len.is_power_of_two() && leaf_start % leaf_len == 0,
                "leaf job ({leaf_start}, {leaf_len}) is not an aligned power of two"
            );
            let local_parent_levels = leaf_len.trailing_zeros() as usize;
            min_local_levels.fetch_min(local_parent_levels, Ordering::Relaxed);
            let mut read_level_start = 0usize;
            let mut read_level_len = n_leaves;
            let mut local_start = leaf_start;
            let mut local_len = leaf_len;
            for _ in 0..local_parent_levels {
                let write_level_start = read_level_start + read_level_len;
                let read = core::slice::from_raw_parts(
                    (tree_ptr as *const Hash).add(read_level_start + local_start),
                    local_len,
                );
                let write = core::slice::from_raw_parts_mut(
                    (tree_ptr as *mut Hash).add(write_level_start + (local_start >> 1)),
                    local_len >> 1,
                );
                merkle::hash_parents_serial(read, write);
                read_level_start = write_level_start;
                read_level_len >>= 1;
                local_start >>= 1;
                local_len >>= 1;
            }
        };

        // Two helpers = this host's E-core count (M1 Max); utility QoS steers
        // them off the P-cores the transform (and the AB-prep join partner)
        // occupy. Queue depth 2× helpers bounds the unhashed window.
        const N_HELPERS: usize = 2;
        // Shallow queue: bounds the unhashed (cache-warm) window; a full
        // queue makes the publisher hash inline on the transform worker.
        // (A deep queue was measured WORSE: by drain time the codeword is
        // DRAM-cold and the staged Merkle read is back, plus overhead.)
        let queue_capacity = 2 * N_HELPERS;
        let (sender, receiver) = sync_channel::<(usize, usize)>(queue_capacity);
        let receiver = Mutex::new(receiver);
        std::thread::scope(|scope| {
            for _ in 0..N_HELPERS {
                scope.spawn(|| {
                    crate::set_utility_qos();
                    loop {
                        let job = receiver.lock().unwrap().recv();
                        match job {
                            Ok(j) => hash_job(j),
                            Err(_) => break,
                        }
                    }
                });
            }
            let on_sub = |start_elem: usize, sub: &[F128]| {
                let base = start_elem / num_ntts;
                let total = sub.len() / num_ntts;
                let mut off = 0usize;
                while off < total {
                    let len = job_leaves.min(total - off);
                    match sender.try_send((base + off, len)) {
                        Ok(()) => {}
                        Err(TrySendError::Full(j) | TrySendError::Disconnected(j)) => hash_job(j),
                    }
                    off += len;
                }
            };
            // Fill fused into the first top pass (from-message): the prep
            // arm overlaps the ENTIRE encode+leaves window instead of a
            // standalone replicate stage burning the overlap budget first —
            // this, not E-core count, is where the challenge tree's commit
            // wall comes from.
            let ntt = AdditiveNttF128::standard(params.k_code());
            ntt.forward_transform_interleaved_from_message_with(
                &mut codeword,
                z_packed,
                num_ntts,
                Some(&on_sub),
            );
            drop(sender);
            // No more jobs can arrive; pull the queued tail onto the main
            // pool while already-claimed helper jobs complete concurrently.
            let mut tail = Vec::with_capacity(queue_capacity);
            {
                let r = receiver.lock().unwrap();
                while let Ok(j) = r.try_recv() {
                    tail.push(j);
                }
            }
            use rayon::prelude::{IntoParallelIterator, ParallelIterator};
            tail.into_par_iter().for_each(hash_job);
        });
    }
    if timing {
        eprintln!(
            "[commit-timing] ntt+leaves: {:.2} ms",
            t_ntt.elapsed().as_secs_f64() * 1e3
        );
    }
    let t_parents = std::time::Instant::now();
    // Every leaf belongs to exactly one job and a job with `len` leaves
    // completes parent levels `1..=log2(len)` over its aligned range, so
    // the shallowest level any job reached is complete across the tree.
    let prehashed_levels = min_local_levels.load(Ordering::Relaxed);
    assert!(
        prehashed_levels <= job_leaves.trailing_zeros() as usize,
        "no leaf job ran"
    );
    let merkle_tree = merkle::merkle_tree_from_prehashed_level(
        tree,
        n_leaves,
        params.merkle_hash,
        prehashed_levels,
    );
    let cap = merkle::cap_layer(&merkle_tree, n_leaves, params.level_zero_cap_depth()).to_vec();
    if timing {
        eprintln!(
            "[commit-timing] merkle top: {:.2} ms",
            t_parents.elapsed().as_secs_f64() * 1e3
        );
    }

    (
        Commitment {
            cap,
            params: params.clone(),
        },
        ProverData {
            codeword,
            merkle_tree,
        },
    )
}

// ---------------------------------------------------------------------------
// High-bit lanes: the layout that makes the integer-lane commit reachable.
//
// The zero padding of a committed stack `q` is a contiguous TAIL (`q` holds
// `dense_words` real words inside a power-of-two array). Ligerito's lane index
// is by construction the LOW `log_batch_size` bits of the message index
// (`ligero_commit`: "the first log_num_interleaved LSB variables ARE the lane
// indices"), so under that labelling the zero tail SMEARS across every lane
// and no lane is wholly zero — there is nothing to drop.
//
// Relabel the lane as the HIGH `log_batch_size` bits instead — lane `l` owns
// the contiguous logical block `q[l·D .. (l+1)·D)`, `D = 2^log_dim` — and the
// tail becomes WHOLE zero lanes `l ≥ t = ceil(dense_words / D)`, which the
// commit simply does not encode or hash. Crucially the relabelling is a
// **variable rotation** of the index bits, so every multilinear extension
// downstream (the jagged weight `f̂_t`, the assist, `b_tilde`) survives it by
// permuting its evaluation point — unlike a tight stride-`t` packing, whose
// `e = t·p + l` is not multilinear in the index bits at all.
//
// [`lane_grid_from_lane_major`] converts the lane-major dense stack into the
// LSB-lane "grid" array Ligerito folds; [`commit_lane_major`] encodes it while
// dropping the zero lanes. See `pcs::open_batch_merged`.
// ---------------------------------------------------------------------------

/// Number of nonzero high-bit lanes of a dense stack: `ceil(dense_words / D)`
/// with `D = 2^log_dim`. Lanes `[t, 2^log_batch_size)` are wholly zero and are
/// not committed. Returns `2^log_batch_size` when the stack is full (the
/// power-of-two case — callers should then keep `num_lanes = None` so the
/// commit stays byte-identical to today's).
pub fn dense_lanes(dense_words: usize, log_batch_size: usize, log_dim: usize) -> usize {
    dense_words
        .div_ceil(1usize << log_dim)
        .clamp(1, 1usize << log_batch_size)
}

/// Transpose the lane-major dense stack `q` (lane `l` = the contiguous block
/// `q[l·D .. (l+1)·D)`) into the LSB-lane grid `g[p·2^log_batch_size + l] =
/// q[l·D + p]` that Ligerito folds — i.e. rotate the index bits so the high
/// `log_batch_size` lane bits become the low ones.
///
/// Cache-blocked over position tiles (one tile is `TILE · 2^log_batch_size`
/// words, which stays in L2), so it runs at near-memcpy speed despite the
/// strided writes.
pub fn lane_grid_from_lane_major(q: &[F128], log_batch_size: usize) -> Vec<F128> {
    let lanes = 1usize << log_batch_size;
    assert!(q.len().is_multiple_of(lanes), "dense stack must fill lanes");
    let d = q.len() >> log_batch_size;
    let mut grid = take_f128(q.len());
    const TILE: usize = 64; // positions per tile
    grid.par_chunks_mut(TILE * lanes)
        .enumerate()
        .for_each(|(tile, out)| {
            let p0 = tile * TILE;
            let n = TILE.min(d - p0);
            for lane in 0..lanes {
                let src = &q[lane * d + p0..lane * d + p0 + n];
                for (p, &v) in src.iter().enumerate() {
                    out[p * lanes + lane] = v;
                }
            }
        });
    grid
}

/// [`commit`] for a LANE-MAJOR message: `q` is the full `2^log_msg_len`-word
/// dense stack, lane `l` being its contiguous block `q[l·D .. (l+1)·D)`.
/// Lanes `[t, 2^log_batch_size)` — the stack's zero tail, `t =
/// params.num_ntts()` — must be identically zero and are neither encoded nor
/// hashed.
///
/// Equivalent to `commit(&extract, params)` on the compacted interleaved
/// message `extract[p·t + l] = q[l·D + p]`, but the transpose happens inside
/// the codeword fill, so it costs no extra pass and no intermediate buffer.
pub fn commit_lane_major(q: &[F128], params: &PcsParams) -> (Commitment, ProverData) {
    params.validate();
    let lanes = 1usize << params.log_batch_size;
    let t = params.num_ntts();
    let d = 1usize << params.log_dim();
    assert!(t <= lanes, "num_ntts {t} exceeds 2^log_batch_size={lanes}");
    assert!(
        q.len() >= t * d && q.len() <= (1usize << params.log_msg_len()) && q.len().is_multiple_of(d),
        "lane-major message length {} invalid for t={t}, d={d}",
        q.len()
    );
    debug_assert!(
        q[t * d..].iter().all(|w| w.is_zero()),
        "lanes >= num_lanes must be identically zero"
    );
    let _ = lanes;
    // THE DEAD-LANE NTT SKIP: trailing all-zero lanes UNDER the committed
    // count — a pinned lane count (the envelope's `lanes*`) covering members
    // whose content needs fewer — are fixed points of every butterfly, so
    // the transform runs on the live prefix only. Value-identical: the fill
    // below still writes the dead slots as zeros and the Merkle hashes the
    // same bytes; only the dead lanes' arithmetic and traffic are skipped.
    // The scan reads only the dead lanes plus the first live one from the
    // top (early-exit on the first nonzero word). `FLOCK_NTT_NO_SKIP=1`
    // disables the skip (live = t, the pre-skip behavior) — the
    // CERTIFICATION knob for alternating A/B benches; the byte-identity
    // oracles pin that both settings produce the same commitment.
    let mut live = t;
    if var_os("FLOCK_NTT_NO_SKIP").is_none() {
        while live > 0 && q[(live - 1) * d..live * d].iter().all(|w| w.is_zero()) {
            live -= 1;
        }
    }
    let codeword_len = params.n_positions() * t;
    let timing = std::env::var_os("FLOCK_COMMIT_TIMING").is_some();
    let t_take = std::time::Instant::now();
    let mut codeword = crate::scratch::take_f128(codeword_len);
    let t_take = t_take.elapsed();
    let t_work = std::time::Instant::now();
    let ntt = AdditiveNttF128::standard(params.k_code());

    // When hashing with BLAKE3 on non-trivial trees with live data, hash each
    // L2-resident (<= 256 KiB) sub-tree's leaves and aligned local parent
    // levels inline as soon as the deep NTT pass finishes it — eliminating the
    // full-codeword DRAM re-read of a separate Merkle stage.
    let inline_merkle =
        live > 0 && params.merkle_hash == HashKind::Blake3 && params.n_leaves() >= 256;
    if inline_merkle {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let n_leaves = params.n_leaves();
        let leaf_size = params.leaf_size_bytes();
        let mut tree: Vec<Hash> = take_hash(2 * n_leaves - 1);
        let min_local_levels = AtomicUsize::new(usize::MAX);
        let tree_ptr = tree.as_mut_ptr() as usize;

        let on_sub = |start_elem: usize, sub: &[F128]| {
            let leaf_start = start_elem / t;
            let leaf_len = sub.len() / t;
            assert!(
                leaf_len.is_power_of_two() && leaf_start.is_multiple_of(leaf_len),
                "leaf job ({leaf_start}, {leaf_len}) is not an aligned power of two"
            );
            // SAFETY: sub-groups partition the finalized codeword into disjoint
            // aligned power-of-two leaf ranges, so each call writes disjoint
            // leaf and local parent slices of `tree`.
            unsafe {
                let bytes = from_raw_parts(sub.as_ptr() as *const u8, leaf_len * leaf_size);
                let outs = core::slice::from_raw_parts_mut(
                    (tree_ptr as *mut Hash).add(leaf_start),
                    leaf_len,
                );
                merkle::hash_leaves_serial(bytes, leaf_size, outs, HashKind::Blake3);
                let local_parent_levels = leaf_len.trailing_zeros() as usize;
                min_local_levels.fetch_min(local_parent_levels, Ordering::Relaxed);
                let mut read_level_start = 0usize;
                let mut read_level_len = n_leaves;
                let mut local_start = leaf_start;
                let mut local_len = leaf_len;
                for _ in 0..local_parent_levels {
                    let write_level_start = read_level_start + read_level_len;
                    let read = from_raw_parts(
                        (tree_ptr as *const Hash).add(read_level_start + local_start),
                        local_len,
                    );
                    let write = core::slice::from_raw_parts_mut(
                        (tree_ptr as *mut Hash).add(write_level_start + (local_start >> 1)),
                        local_len >> 1,
                    );
                    merkle::hash_parents_serial(read, write);
                    read_level_start = write_level_start;
                    read_level_len >>= 1;
                    local_start >>= 1;
                    local_len >>= 1;
                }
            }
        };

        ntt.forward_transform_interleaved_from_lane_major_with(
            &mut codeword,
            q,
            t,
            live,
            d,
            Some(&on_sub),
        );
        let prehashed_levels = min_local_levels.load(Ordering::Relaxed);
        assert!(
            prehashed_levels <= n_leaves.trailing_zeros() as usize,
            "no leaf job ran"
        );
        let merkle_tree = merkle::merkle_tree_from_prehashed_level(
            tree,
            n_leaves,
            HashKind::Blake3,
            prehashed_levels,
        );
        let cap = cap_layer(&merkle_tree, n_leaves, params.level_zero_cap_depth()).to_vec();
        if timing {
            eprintln!(
                "[commit-timing] scan+take {:.2} ms | fused lane-major ntt+merkle {:.2} ms",
                t_take.as_secs_f64() * 1e3,
                t_work.elapsed().as_secs_f64() * 1e3
            );
        }
        return (
            Commitment {
                cap,
                params: params.clone(),
            },
            ProverData {
                codeword,
                merkle_tree,
            },
        );
    }

    ntt.forward_transform_interleaved_from_lane_major_with(&mut codeword, q, t, live, d, None);
    if timing {
        eprintln!(
            "[commit-timing] scan+take {:.2} ms | fused lane-major ntt {:.2} ms",
            t_take.as_secs_f64() * 1e3,
            t_work.elapsed().as_secs_f64() * 1e3
        );
    }
    commit_merkle(codeword, params)
}

/// Streaming variant of [`commit_lane_major`] for BLAKE3 lane counts `t <= 64`:
/// encodes and hashes only 4 lanes at a time into the L0 Merkle leaf CVs,
/// returning `ProverData { codeword: Vec::new(), merkle_tree }` (`cap` and
/// `merkle_tree` are bit-identical to [`commit_lane_major`]).
///
/// Callers paired with [`crate::pcs::ligerito::affine::prove_affine_l0`] pass
/// `&[]` as `l0_codeword`, triggering on-demand L0 query row recomputation
/// directly from `q` (which avoids retaining the ~29–32 GiB `l0_codeword`).
/// Falls back to [`commit_lane_major`] when `params.merkle_hash != HashKind::Blake3`
/// or `t > 64`.
pub fn commit_lane_major_streaming(q: &[F128], params: &PcsParams) -> (Commitment, ProverData) {
    params.validate();
    let t = params.num_ntts();
    if params.merkle_hash != HashKind::Blake3 || t > 64 || t == 0 {
        return commit_lane_major(q, params);
    }
    let lanes = 1usize << params.log_batch_size;
    let d = 1usize << params.log_dim();
    assert!(t <= lanes, "num_ntts {t} exceeds 2^log_batch_size={lanes}");
    assert!(
        q.len() >= t * d && q.len() <= (1usize << params.log_msg_len()) && q.len().is_multiple_of(d),
        "lane-major message length {} invalid for t={t}, d={d}",
        q.len()
    );
    debug_assert!(
        q[t * d..].iter().all(|w| w.is_zero()),
        "lanes >= num_lanes must be identically zero"
    );
    let mut live = t;
    if var_os("FLOCK_NTT_NO_SKIP").is_none() {
        while live > 0 && q[(live - 1) * d..live * d].iter().all(|w| w.is_zero()) {
            live -= 1;
        }
    }

    let timing = std::env::var_os("FLOCK_COMMIT_TIMING").is_some();
    let t_start = std::time::Instant::now();

    let n_leaves = params.n_leaves();
    debug_assert_eq!(n_leaves, params.n_positions());
    let mut tree: Vec<Hash> = take_hash(2 * n_leaves - 1);
    let iv = merkle::blake3_iv_hash();
    let inline_fuse = live > 0 && n_leaves >= 256;
    if !inline_fuse {
        tree[..n_leaves].par_chunks_mut(4096).for_each(|c| c.fill(iv));
    }

    let ntt = AdditiveNttF128::standard(params.k_code());
    let first_batch_lanes = t.min(4);
    let mut batch_buf = if live > 0 {
        slab_take_f128(first_batch_lanes * n_leaves)
    } else {
        SlabBuf::empty()
    };

    let n_batches = t.div_ceil(4);
    let mut prehashed_levels = 0usize;
    for b in 0..n_batches {
        let l0 = b * 4;
        let l1 = (l0 + 4).min(t);
        let rem_lanes = l1 - l0;
        let batch_live = live.saturating_sub(l0).min(rem_lanes);
        let valid_bytes = rem_lanes * size_of::<F128>();
        let is_first = b == 0;
        let is_last = b + 1 == n_batches;
        if batch_live == 0 {
            merkle::blake3_absorb_zero_leaf_blocks(
                valid_bytes,
                is_first,
                is_last,
                &mut tree[..n_leaves],
            );
        } else if inline_fuse {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let min_local_levels = AtomicUsize::new(usize::MAX);
            let tree_ptr = tree.as_mut_ptr() as usize;
            let on_sub = |start_elem: usize, sub: &[F128]| {
                let leaf_start = start_elem / rem_lanes;
                let leaf_len = sub.len() / rem_lanes;
                assert!(
                    leaf_len.is_power_of_two() && leaf_start.is_multiple_of(leaf_len),
                    "leaf job ({leaf_start}, {leaf_len}) is not an aligned power of two"
                );
                // SAFETY: `on_sub` calls cover pairwise-disjoint aligned power-of-two leaf
                // ranges across the entire codeword, owning `leaf_start..leaf_start + leaf_len`
                // and its strict subtree internal nodes in `tree`.
                unsafe {
                    let bytes = from_raw_parts(sub.as_ptr() as *const u8, leaf_len * valid_bytes);
                    let outs = core::slice::from_raw_parts_mut(
                        (tree_ptr as *mut Hash).add(leaf_start),
                        leaf_len,
                    );
                    if is_first {
                        outs.fill(iv);
                    }
                    merkle::blake3_absorb_leaf_blocks_inline(
                        bytes,
                        valid_bytes,
                        is_first,
                        is_last,
                        outs,
                    );
                    if is_last {
                        let local_parent_levels = leaf_len.trailing_zeros() as usize;
                        min_local_levels.fetch_min(local_parent_levels, Ordering::Relaxed);
                        let mut read_level_start = 0usize;
                        let mut read_level_len = n_leaves;
                        let mut local_start = leaf_start;
                        let mut local_len = leaf_len;
                        for _ in 0..local_parent_levels {
                            let write_level_start = read_level_start + read_level_len;
                            let read = from_raw_parts(
                                (tree_ptr as *const Hash).add(read_level_start + local_start),
                                local_len,
                            );
                            let write = core::slice::from_raw_parts_mut(
                                (tree_ptr as *mut Hash)
                                    .add(write_level_start + (local_start >> 1)),
                                local_len >> 1,
                            );
                            merkle::hash_parents_serial(read, write);
                            read_level_start = write_level_start;
                            read_level_len >>= 1;
                            local_start >>= 1;
                            local_len >>= 1;
                        }
                    }
                }
            };
            let batch_elems = rem_lanes * n_leaves;
            let batch_slice = &mut batch_buf[..batch_elems];
            ntt.forward_transform_interleaved_from_lane_major_with(
                batch_slice,
                &q[l0 * d..l1 * d],
                rem_lanes,
                batch_live,
                d,
                Some(&on_sub),
            );
            if is_last {
                let min_lv = min_local_levels.load(Ordering::Relaxed);
                if min_lv != usize::MAX {
                    prehashed_levels = min_lv;
                }
            }
        } else {
            let batch_elems = rem_lanes * n_leaves;
            let batch_slice = &mut batch_buf[..batch_elems];
            ntt.forward_transform_interleaved_from_lane_major_with(
                batch_slice,
                &q[l0 * d..l1 * d],
                rem_lanes,
                batch_live,
                d,
                None,
            );
            // SAFETY: `batch_slice` holds `batch_elems` initialized `F128`s (`16` bytes each).
            let bytes = unsafe {
                from_raw_parts(batch_slice.as_ptr() as *const u8, batch_elems * size_of::<F128>())
            };
            merkle::blake3_absorb_leaf_blocks(
                bytes,
                valid_bytes,
                is_first,
                is_last,
                &mut tree[..n_leaves],
            );
        }
    }
    drop(batch_buf);

    let merkle_tree = merkle::merkle_tree_from_prehashed_level(
        tree,
        n_leaves,
        HashKind::Blake3,
        prehashed_levels,
    );
    let cap = cap_layer(&merkle_tree, n_leaves, params.level_zero_cap_depth()).to_vec();
    if timing {
        eprintln!(
            "[commit-timing] streaming 4-lane commit_lane_major {:.2} ms (t={t}, live={live})",
            t_start.elapsed().as_secs_f64() * 1e3
        );
    }
    (
        Commitment {
            cap,
            params: params.clone(),
        },
        ProverData {
            codeword: Vec::new(),
            merkle_tree,
        },
    )
}

/// [`replicate_message_fill`] for a lane-major message: fill `codeword` with
/// `2^r` replicas of the transposed `t`-lane extract, `msg[p·t + l] =
/// q[l·D + p]`. Uses L1-tiled inner sub-blocks to keep writes cache-resident.
#[cfg(test)]
fn replicate_lane_major_fill(codeword: &mut [F128], q: &[F128], t: usize, d: usize) {
    crate::ntt::additive_ntt_f128::replicate_lane_major_tiled(codeword, q, t, d);
}

/// Fill `codeword` with `2^r` replicas of `msg` (`r = log2(codeword.len() /
/// msg.len())`) — the exact state after the first `r` forward-NTT layers on
/// the zero-padded coefficient vector `[msg, 0, …, 0]`. Pair with
/// `forward_transform_interleaved_from_layer(…, r)`. Every slot of `codeword`
/// is written (input contents may be stale/uninit).
pub(crate) fn replicate_message_fill(codeword: &mut [F128], msg: &[F128]) {
    let msg_len = msg.len();
    debug_assert!(codeword.len().is_multiple_of(msg_len));
    const COPY_CHUNK: usize = 1 << 16;
    // Fast finer-grained path only when the chunk size divides `msg_len` (so a
    // COPY_CHUNK-aligned slice never straddles a replica boundary). On the
    // integer-lane commit `msg_len = t · 2^log_dim` is not a power of two, but
    // for real commit sizes `2^log_dim ≥ 2^16 = COPY_CHUNK` still divides it;
    // the guard falls back to per-replica copies otherwise.
    if msg_len >= COPY_CHUNK && msg_len.is_multiple_of(COPY_CHUNK) {
        codeword
            .par_chunks_mut(COPY_CHUNK)
            .enumerate()
            .for_each(|(i, dst)| {
                let src_off = (i * COPY_CHUNK) % msg_len;
                dst.copy_from_slice(&msg[src_off..src_off + dst.len()]);
            });
    } else {
        // One full copy of `msg` per replica (parallel across replicas). Each
        // chunk is exactly `msg_len` long since `codeword.len()` is a multiple.
        codeword.par_chunks_mut(msg_len).for_each(|rep| {
            rep.copy_from_slice(msg);
        });
    }
}

/// Shared tail of [`commit`] / [`commit_into`]: interleaved forward additive
/// NTT (RS-encode every lane) then the initial Merkle tree over codeword rows.
#[cfg(test)]
fn finalize_commit(
    codeword: Vec<F128>,
    live_lanes: usize,
    params: &PcsParams,
) -> (Commitment, ProverData) {
    let codeword = commit_encode_finish(codeword, live_lanes, params);
    commit_merkle(codeword, params)
}

/// Stage-1 tail: the interleaved forward NTT only (live-lane aware),
/// returning the encoded codeword (Merkle via [`commit_merkle`]).
fn commit_encode_finish(
    mut codeword: Vec<F128>,
    live_lanes: usize,
    params: &PcsParams,
) -> Vec<F128> {
    let timing = std::env::var_os("FLOCK_COMMIT_TIMING").is_some();
    let t_ntt = std::time::Instant::now();
    // ---- Interleaved forward additive NTT: 2^log_batch_size independent
    // sub-NTTs with shared twiddles. Each sub-NTT operates on its lane of the
    // SoA buffer. The first `log_inv_rate` layers were pre-applied by the
    // caller's replicate-fill (commit_into), so start past them. Lanes
    // `live_lanes..num_ntts` are identically zero (the caller's contract) and
    // ride through untouched — zero lanes encode to zero codewords, so the
    // buffer the Merkle hashes is byte-identical to the full transform's.
    let ntt = AdditiveNttF128::standard(params.k_code());
    ntt.forward_transform_interleaved_live_from_layer(
        &mut codeword,
        params.num_ntts(),
        live_lanes,
        params.log_inv_rate,
    );
    if timing {
        eprintln!(
            "[commit-timing] ntt: {:.2} ms",
            t_ntt.elapsed().as_secs_f64() * 1e3
        );
    }
    codeword
}

/// Stage 2 of the commit: Merkle tree over the encoded codeword.
pub fn commit_merkle(codeword: Vec<F128>, params: &PcsParams) -> (Commitment, ProverData) {
    let timing = std::env::var_os("FLOCK_COMMIT_TIMING").is_some();
    let t_merkle = std::time::Instant::now();

    // ---- Merkle commitment: one leaf per codeword position = num_ntts F128.
    // Zero-copy: cast the codeword Vec<F128> directly to &[u8]. F128 is
    // repr(C, align(16)) with two u64s laid out little-endian — same bytes
    // as the explicit lo.to_le_bytes() + hi.to_le_bytes() serialization.
    let codeword_bytes: &[u8] = unsafe {
        from_raw_parts(
            codeword.as_ptr() as *const u8,
            codeword.len() * size_of::<F128>(),
        )
    };
    // Initial tree: one leaf per codeword position, each containing the
    // row-batch lanes (num_ntts F_{2^128} values = 2^log_batch_size). This is
    // Ligerito's L0 commitment.
    let merkle_tree = merkle_tree(codeword_bytes, params.n_leaves(), params.merkle_hash);
    let cap = cap_layer(
        &merkle_tree,
        params.n_leaves(),
        params.level_zero_cap_depth(),
    )
    .to_vec();
    if timing {
        eprintln!(
            "[commit-timing] merkle: {:.2} ms",
            t_merkle.elapsed().as_secs_f64() * 1e3
        );
    }

    (
        Commitment {
            cap,
            params: params.clone(),
        },
        ProverData {
            codeword,
            merkle_tree,
        },
    )
}

/// Tag the current thread as background QoS. On macOS the scheduler then
/// strongly prefers efficiency (E) cores — ideal for the fault/bandwidth-bound
/// codeword pre-fault, which we want OFF the performance cores running witness
/// generation. No-op on other platforms.
#[cfg(target_os = "macos")]
fn set_background_qos() {
    // QOS_CLASS_BACKGROUND = 0x09. Declared inline to avoid a libc dependency.
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    unsafe {
        let _ = pthread_set_qos_class_self_np(0x09, 0);
    }
}
#[cfg(not(target_os = "macos"))]
fn set_background_qos() {}

/// Allocate + zero-fill (pre-fault) the codeword buffer that [`commit_into`]
/// will consume, on a background-QoS (E-core) thread, **while** `gen` runs on
/// the caller's performance threads. Returns `(Some(buf), gen_result)`.
///
/// The codeword alloc is page-fault-bound (first-touch of a fresh 64–512 MB
/// buffer) and scales ~1.0×, so overlapping it with witness generation hides it
/// almost entirely (measured ~99% at m=29 — see `benches/ecore_offload_probe`).
///
/// **Gated for honest single-threaded behavior:** when the rayon pool has ≤ 1
/// thread (i.e. `RAYON_NUM_THREADS=1`), this spawns **zero** OS threads — it
/// runs `gen` and returns `None`, leaving [`commit`] to allocate inline. The
/// whole offload is therefore invisible to truly-serial runs.
pub fn prefault_codeword_during<R>(
    params: &PcsParams,
    generate: impl FnOnce() -> R,
) -> (Option<Vec<F128>>, R) {
    if current_num_threads() <= 1 || var_os("FLOCK_NO_PREFAULT").is_some() {
        // Truly single-threaded (or explicitly disabled): no extra OS thread;
        // commit allocates inline. FLOCK_NO_PREFAULT lets benchmarks A/B the
        // offload and keeps fixed-thread-count sweeps honest.
        return (None, generate());
    }
    let codeword_len = params.n_positions() * params.num_ntts();
    // Warm path: a pooled buffer is already resident — there is nothing to
    // pre-fault, and commit_into writes every slot itself. Skip the thread.
    if let Some(buf) = try_take_f128(codeword_len) {
        return (Some(buf), generate());
    }
    // Cold path: allocate + first-touch on a background-QoS thread, hidden
    // under witness generation. (commit_into rewrites all slots, so the
    // zero values themselves don't matter — the page faults do.)
    scope(|s| {
        let h = s.spawn(move || {
            set_background_qos();
            let mut buf = alloc_maybe_uninit_vec::<F128>(codeword_len);
            // SAFETY: `F128` is `Zeroable`; zeroing initializes every slot and
            // faults every page.
            unsafe {
                write_bytes(buf.as_mut_ptr(), 0u8, codeword_len);
                assume_init_vec(buf)
            }
        });
        let r = generate();
        (Some(h.join().unwrap()), r)
    })
}

#[cfg(test)]
mod tests {
    use core::slice::from_raw_parts;

    use crate::{
        merkle::{cap_layer, merkle_tree},
        ntt::AdditiveNttF128,
        pcs::{
            commit::{
                BatchedGrinding, F128, FoldGrinding, Grinding, HashKind, LOG_PACKING,
                LincheckGrinding, OpeningGrinding, PcsParams, ZerocheckGrinding, commit,
                commit_encode, commit_into_pipelined, commit_lane_major,
                commit_lane_major_streaming, commit_merkle, dense_lanes, finalize_commit,
                lane_grid_from_lane_major, replicate_lane_major_fill,
            },
            ligerito::LigeritoProfile,
            pack::pack_witness,
        },
        scratch::take_f128,
        test_rng::Rng,
    };

    /// The Ligerito configs derived from `PcsParams` must carry the params'
    /// Merkle hash, not the embedded security config's `hash` field. If they
    /// diverge, the L0 commitment and the recursive levels are built under
    /// different hashes and nothing verifies — silently, and only at the
    /// geometries that reach recursion.
    #[test]
    fn ligerito_configs_inherit_the_params_merkle_hash() {
        let mut params = default_params(22);
        params.log_batch_size = 6;

        assert_eq!(params.merkle_hash, HashKind::Blake3);
        assert_eq!(
            params.ligerito_prover_config().unwrap().merkle_hash,
            HashKind::Blake3
        );

        params.merkle_hash = HashKind::Sha256;
        assert_eq!(
            params.ligerito_prover_config().unwrap().merkle_hash,
            HashKind::Sha256,
            "prover config must follow PcsParams, not the embedded TOML"
        );
        assert_eq!(
            params.ligerito_verifier_config().unwrap().merkle_hash,
            HashKind::Sha256,
            "verifier config must follow PcsParams, not the embedded TOML"
        );
    }

    fn default_params(m: usize) -> PcsParams {
        PcsParams {
            m,
            log_inv_rate: 1,
            log_batch_size: 1,
            profile: Default::default(),
            num_lanes: None,
            merkle_hash: Default::default(),
        }
    }

    #[test]
    fn fast_slim_and_secure_enable_every_non_ligerito_grinding_family() {
        for profile in [
            LigeritoProfile::Fast,
            LigeritoProfile::Slim,
            LigeritoProfile::Secure,
        ] {
            let mut params = default_params(22);
            params.profile = profile;
            assert_eq!(
                params.zerocheck_grinding(),
                ZerocheckGrinding::per_challenge_128()
            );
            assert_eq!(
                params.lincheck_grinding(),
                LincheckGrinding::per_challenge_128()
            );
            assert_eq!(params.element_grinding(), Grinding::per_challenge_128());
            assert_eq!(
                params.opening_grinding(),
                OpeningGrinding::per_challenge_128()
            );
            assert_eq!(
                params.product_gkr_grinding(),
                BatchedGrinding::per_challenge_128()
            );
            assert_eq!(
                params.matrix_fold_grinding(),
                FoldGrinding::per_challenge_128()
            );
        }
    }

    #[test]
    fn hundred_bit_profiles_keep_non_ligerito_grinding_disabled() {
        for profile in [LigeritoProfile::Fast100, LigeritoProfile::Slim100] {
            let mut params = default_params(22);
            params.profile = profile;
            assert_eq!(params.zerocheck_grinding(), ZerocheckGrinding::disabled());
            assert_eq!(params.lincheck_grinding(), LincheckGrinding::disabled());
            assert_eq!(params.element_grinding(), Grinding::disabled());
            assert_eq!(params.opening_grinding(), OpeningGrinding::disabled());
            assert_eq!(params.product_gkr_grinding(), BatchedGrinding::disabled());
            assert_eq!(params.matrix_fold_grinding(), FoldGrinding::disabled());
        }
    }

    /// The replicate-fill + start-at-layer-`log_inv_rate` fast path must be
    /// byte-identical to the definitional encoding: zero-padded coefficients
    /// through the FULL forward NTT. Covers rate 1/2 and 1/4 and both
    /// interleaving widths.
    /// Leaf-fused commit == staged commit, bit for bit (root, tree,
    /// codeword) — m=22 exercises the scalar-fallback hook (one whole-buffer
    /// callback), m=25 the deep-pass per-sub-group hooks. The pool size
    /// sets the deep pass's sub-group size (256 rows at 128 threads for
    /// m=25), so every job shape the publisher can emit — the 1024-leaf cap
    /// and sub-group-sized jobs below it — is covered.
    #[test]
    fn pipelined_commit_matches_staged() {
        for threads in [2usize, 8, 32, 128] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for m in [22usize, 25] {
                    let mut params = default_params(m);
                    params.merkle_hash = HashKind::Blake3;
                    params.log_batch_size = 5;
                    let mut rng = Rng::new(0xF05E ^ m as u64);
                    let bits = rng.bits(1 << m);
                    let z_packed = crate::pcs::pack::pack_witness(&bits, m);
                    let (c_a, d_a) = {
                        let cw = commit_encode(&z_packed, &params);
                        commit_merkle(cw, &params)
                    };
                    let buf = crate::scratch::take_f128(params.codeword_len_f128());
                    let (c_b, d_b) = commit_into_pipelined(&z_packed, &params, buf);
                    assert_eq!(c_a.cap, c_b.cap, "m={m} threads={threads}: cap mismatch");
                    assert_eq!(
                        d_a.merkle_tree, d_b.merkle_tree,
                        "m={m} threads={threads}: tree mismatch"
                    );
                    assert_eq!(
                        d_a.codeword, d_b.codeword,
                        "m={m} threads={threads}: codeword mismatch"
                    );
                }
            });
        }
    }

    #[test]
    fn commit_matches_full_ntt_oracle() {
        let mut rng = Rng::new(0xFEED);
        for (m, log_inv_rate, log_batch_size) in [(10, 1, 1), (12, 1, 2), (12, 2, 1), (14, 2, 3)] {
            let params = PcsParams {
                m,
                log_inv_rate,
                log_batch_size,
                profile: Default::default(),
                num_lanes: None,
                merkle_hash: Default::default(),
            };
            let z = rng.bits(1 << m);
            let z_packed = pack_witness(&z, m);

            let (commitment, pd) = commit(&z_packed, &params);

            // Oracle: explicit [z, 0, …, 0] coefficients, full NTT from layer 0.
            let mut oracle = vec![F128::ZERO; params.codeword_len_f128()];
            oracle[..z_packed.len()].copy_from_slice(&z_packed);
            let ntt = AdditiveNttF128::standard(params.k_code());
            ntt.forward_transform_interleaved(&mut oracle, params.num_ntts());

            assert_eq!(
                pd.codeword, oracle,
                "codeword mismatch at m={m} r={log_inv_rate}"
            );
            let oracle_bytes: &[u8] =
                unsafe { from_raw_parts(oracle.as_ptr() as *const u8, oracle.len() * 16) };
            let oracle_tree = merkle_tree(oracle_bytes, params.n_leaves(), params.merkle_hash);
            let oracle_cap = cap_layer(
                &oracle_tree,
                params.n_leaves(),
                params.level_zero_cap_depth(),
            );
            assert_eq!(
                commitment.cap, oracle_cap,
                "cap mismatch at m={m} r={log_inv_rate}"
            );
        }
    }

    /// Oracle 1 (pow2 byte-identity anchor) at the commit level: committing
    /// `num_lanes = Some(2^log_batch_size)` is byte-identical — root, codeword,
    /// and full Merkle tree — to the default `num_lanes = None`. This is the
    /// safety net: the integer-lane path collapses to today's path at full
    /// lane utilization.
    #[test]
    fn commit_pow2_num_lanes_byte_identical() {
        let mut rng = Rng::new(0xA0C1);
        for (m, log_inv_rate, log_batch_size) in [(10, 1, 1), (12, 1, 2), (12, 2, 1), (14, 2, 3)] {
            let full = 1usize << log_batch_size;
            let base = PcsParams {
                m,
                log_inv_rate,
                log_batch_size,
                profile: Default::default(),
                num_lanes: None,
                merkle_hash: Default::default(),
            };
            let explicit = PcsParams {
                num_lanes: Some(full),
                ..base.clone()
            };
            let z = rng.bits(1 << m);
            let z_packed = pack_witness(&z, m);
            let (c_none, pd_none) = commit(&z_packed, &base);
            let (c_full, pd_full) = commit(&z_packed, &explicit);
            assert_eq!(c_none.cap, c_full.cap, "cap diverged (m={m})");
            assert_eq!(pd_none.codeword, pd_full.codeword, "codeword diverged");
            assert_eq!(pd_none.merkle_tree, pd_full.merkle_tree, "tree diverged");
        }
    }

    /// THE DEAD-LANE NTT SKIP is invisible at the commit level: a lane-major
    /// commit whose top CONTENT lanes are zero (a pinned lane count above the
    /// content's — the envelope's `lanes*` covering a smaller member)
    /// produces the byte-identical (Commitment, ProverData) that the full
    /// transform does — codeword, Merkle tree and cap alike.
    #[test]
    fn commit_lane_major_dead_lane_skip_byte_identical() {
        let mut rng = Rng::new(0xDEAD_1A6E);
        for (m, log_inv_rate, log_batch_size) in [(12, 1, 3), (14, 2, 3), (15, 1, 4)] {
            let full = 1usize << log_batch_size;
            let log_dim = (m - LOG_PACKING) - log_batch_size;
            let d = 1usize << log_dim;
            // Committed lanes t (the pin), content lanes c ≤ t (the member).
            for (t, c) in [
                (full - 1, full / 2),
                (full - 1, full - 2),
                (full / 2 + 1, 1),
                (full - 1, 0),
            ] {
                let params = PcsParams {
                    m,
                    log_inv_rate,
                    log_batch_size,
                    profile: Default::default(),
                    num_lanes: Some(t),
                    merkle_hash: Default::default(),
                };
                // Lane-major full stack: the content lanes are exactly the
                // first c·d words; lanes c..t are the dead-but-committed
                // region, lanes t.. never commit.
                let mut q = vec![F128::ZERO; 1usize << (m - LOG_PACKING)];
                let content = rng.f128_vec(c * d);
                q[..c * d].copy_from_slice(&content);

                let (c_skip, pd_skip) = commit_lane_major(&q, &params);
                // The full-transform reference: the same fill, live = t.
                let mut codeword = take_f128(params.codeword_len_f128());
                replicate_lane_major_fill(&mut codeword, &q, t, d);
                let (c_ref, pd_ref) = finalize_commit(codeword, t, &params);
                assert_eq!(c_skip.cap, c_ref.cap, "cap (m={m}, t={t}, c={c})");
                assert_eq!(
                    pd_skip.codeword, pd_ref.codeword,
                    "codeword (m={m}, t={t}, c={c})"
                );
                assert_eq!(
                    pd_skip.merkle_tree, pd_ref.merkle_tree,
                    "tree (m={m}, t={t}, c={c})"
                );
            }
        }
    }

    /// Oracle 2 (integer-lane encode correctness) at the commit level: the
    /// `t`-lane commit of a dense message `q` (length `t·2^log_dim`) produces
    /// a codeword whose real lane `l` is byte-identical to lane `l` of the
    /// `2^log_batch_size`-lane commit of `q` zero-padded in the lane
    /// dimension. The committed codeword and Merkle tree are strictly smaller
    /// (t < 2^log_batch_size lanes), and the root is over `t·16`-byte leaves.
    #[test]
    fn commit_integer_lanes_encode_oracle() {
        let mut rng = Rng::new(0x1A6E_C0);
        // (m, log_inv_rate, log_batch_size) with several non-power-of-two t.
        for (m, log_inv_rate, log_batch_size) in [(12, 1, 3), (14, 2, 3), (15, 1, 4)] {
            let full = 1usize << log_batch_size;
            let log_dim = (m - LOG_PACKING) - log_batch_size;
            let dim = 1usize << log_dim;
            for t in [full / 2 + 1, full - 1, (full * 3) / 4] {
                let t_params = PcsParams {
                    m,
                    log_inv_rate,
                    log_batch_size,
                    profile: Default::default(),
                    num_lanes: Some(t),
                    merkle_hash: Default::default(),
                };
                let full_params = PcsParams {
                    num_lanes: None,
                    ..t_params.clone()
                };

                // Dense t-lane message q[pos*t + lane].
                let q = rng.f128_vec(t * dim);
                // Zero-pad the lane dimension to `full` lanes.
                let mut q_padded = vec![F128::ZERO; full * dim];
                for pos in 0..dim {
                    for lane in 0..t {
                        q_padded[pos * full + lane] = q[pos * t + lane];
                    }
                }

                let (_c_t, pd_t) = commit(&q, &t_params);
                let (_c_full, pd_full) = commit(&q_padded, &full_params);

                assert_eq!(pd_t.codeword.len(), t_params.codeword_len_f128());
                assert!(
                    pd_t.codeword.len() < pd_full.codeword.len(),
                    "integer-lane codeword must be smaller"
                );
                assert!(
                    pd_t.merkle_tree.len() < pd_full.merkle_tree.len()
                        || t_params.n_leaves() == full_params.n_leaves(),
                    "n_leaves unchanged, so tree node count matches"
                );
                assert_eq!(t_params.n_leaves(), full_params.n_leaves());

                let n_positions = t_params.n_positions();
                for pos in 0..n_positions {
                    for lane in 0..t {
                        assert_eq!(
                            pd_t.codeword[pos * t + lane],
                            pd_full.codeword[pos * full + lane],
                            "lane {lane} pos {pos} diverged (m={m}, t={t})"
                        );
                    }
                }

                // Root is the Merkle tree over t-wide leaves of pd_t.codeword.
                let bytes: &[u8] = unsafe {
                    from_raw_parts(
                        pd_t.codeword.as_ptr() as *const u8,
                        pd_t.codeword.len() * 16,
                    )
                };
                let tree = merkle_tree(bytes, t_params.n_leaves(), t_params.merkle_hash);
                let cap = cap_layer(&tree, t_params.n_leaves(), t_params.level_zero_cap_depth());
                assert_eq!(cap, _c_t.cap, "cap must be over t-wide leaves");
            }
        }
    }

    /// High-bit lanes (Oracle 3): the lane-grid commit of a lane-major dense
    /// stack `q` — whose real data is the contiguous prefix `q[..dense]`, so
    /// lanes `≥ t` are wholly zero — is byte-identical to the plain `t`-lane
    /// commit of the compacted message. I.e. `commit_lane_major` really is
    /// "encode the `t` real lanes and nothing else", and the transpose
    /// `lane_grid_from_lane_major` is its inverse-consistent partner.
    ///
    /// Also pins the two structural facts the whole scheme rests on: the
    /// transpose is a pure index-bit rotation (`g[p·L + l] = q[l·D + p]`), and
    /// a CONTIGUOUS zero tail of `q` becomes WHOLE zero lanes of `g` — which
    /// is exactly what today's LSB-lane labelling fails to give.
    #[test]
    fn lane_grid_commit_matches_compacted_message() {
        for (m, log_inv_rate, log_batch_size) in [(12, 1, 3), (14, 2, 3), (15, 1, 4)] {
            let lanes = 1usize << log_batch_size;
            let log_dim = (m - LOG_PACKING) - log_batch_size;
            let d = 1usize << log_dim;
            // A dense stack that leaves the top few lanes empty.
            for spare in [1usize, 2, lanes / 2] {
                let t = lanes - spare;
                let dense = (t - 1) * d + d / 3; // real prefix, mid-lane end
                let mut q = vec![F128::ZERO; lanes * d];
                for (i, w) in q[..dense].iter_mut().enumerate() {
                    *w = F128 {
                        lo: i as u64 + 1,
                        hi: 0xA5,
                    };
                }
                assert_eq!(dense_lanes(dense, log_batch_size, log_dim), t);

                let grid = lane_grid_from_lane_major(&q, log_batch_size);
                // The rotation, and the whole-zero-lane property.
                for lane in 0..lanes {
                    for p in 0..d {
                        assert_eq!(grid[p * lanes + lane], q[lane * d + p]);
                    }
                }
                for chunk in grid.chunks(lanes) {
                    assert!(
                        chunk[t..].iter().all(|w| w.is_zero()),
                        "lanes >= t must be wholly zero"
                    );
                }

                let params = PcsParams {
                    m,
                    log_inv_rate,
                    log_batch_size,
                    profile: Default::default(),
                    num_lanes: Some(t),
                    merkle_hash: Default::default(),
                };
                // Reference: the plain t-lane commit of the compacted message.
                let mut extract = vec![F128::ZERO; t * d];
                for p in 0..d {
                    extract[p * t..(p + 1) * t].copy_from_slice(&grid[p * lanes..p * lanes + t]);
                }
                let (c_ref, pd_ref) = commit(&extract, &params);
                let (c_grid, pd_grid) = commit_lane_major(&q, &params);
                assert_eq!(c_ref.cap, c_grid.cap, "cap diverged (m={m}, t={t})");
                assert_eq!(pd_ref.codeword, pd_grid.codeword, "codeword diverged");
                assert_eq!(pd_ref.merkle_tree, pd_grid.merkle_tree, "tree diverged");
            }
        }
    }

    #[test]
    fn commit_runs_and_produces_root() {
        let mut rng = Rng::new(42);
        for m in [8usize, 10, 12] {
            let z = rng.bits(1 << m);
            let z_packed = pack_witness(&z, m);
            let params = default_params(m);
            let (commitment, prover_data) = commit(&z_packed, &params);
            assert_eq!(prover_data.codeword.len(), params.codeword_len_f128());
            assert_eq!(
                cap_layer(
                    &prover_data.merkle_tree,
                    params.n_leaves(),
                    params.level_zero_cap_depth(),
                ),
                commitment.cap
            );
            assert_eq!(z_packed.len(), 1 << params.log_msg_len());
        }
    }

    #[test]
    fn commit_is_deterministic() {
        let mut rng = Rng::new(7);
        let m = 10;
        let z = rng.bits(1 << m);
        let z_packed = pack_witness(&z, m);
        let params = default_params(m);
        let (c1, _) = commit(&z_packed, &params);
        let (c2, _) = commit(&z_packed, &params);
        assert_eq!(c1.cap, c2.cap);
    }

    #[test]
    fn commit_root_sensitive_to_witness() {
        let mut rng = Rng::new(99);
        let m = 10;
        let mut z = rng.bits(1 << m);
        let params = default_params(m);
        let (c1, _) = commit(&pack_witness(&z, m), &params);
        z[7] ^= true;
        let (c2, _) = commit(&pack_witness(&z, m), &params);
        assert_ne!(c1.cap, c2.cap);
    }

    #[test]
    fn rs_encoding_is_linear() {
        let mut rng = Rng::new(123);
        let m = 9;
        let params = default_params(m);
        let z1 = rng.bits(1 << m);
        let z2 = rng.bits(1 << m);
        let z_xor: Vec<bool> = z1.iter().zip(&z2).map(|(a, b)| a ^ b).collect();
        let pack = |z: &[bool]| pack_witness(z, m);
        let (_, pd1) = commit(&pack(&z1), &params);
        let (_, pd2) = commit(&pack(&z2), &params);
        let (_, pd_x) = commit(&pack(&z_xor), &params);
        for (i, (&c1, &c2)) in pd1.codeword.iter().zip(&pd2.codeword).enumerate() {
            assert_eq!(c1 + c2, pd_x.codeword[i], "linearity fails at i={i}");
        }
    }

    #[test]
    fn codeword_doubles_message_length() {
        let mut rng = Rng::new(2);
        let m = 10;
        let params = default_params(m);
        let z = rng.bits(1 << m);
        let z_packed = pack_witness(&z, m);
        let (_, pd) = commit(&z_packed, &params);
        assert_eq!(pd.codeword.len(), 2 * z_packed.len());
    }

    #[test]
    #[ignore = "microbenchmark for commit_lane_major and interleaved NTT"]
    fn bench_commit_lane_major_ntt() {
        use std::time::Instant;
        let threads = rayon::current_num_threads();
        println!("=== commit_lane_major + interleaved NTT bench (threads={threads}) ===");
        for (m, t, iters) in [
            (26usize, 58usize, 5usize),
            (28, 58, 5),
            (30, 58, 3),
            (31, 61, 3),
            (32, 61, 3),
            (33, 61, 3),
        ] {
            let params = PcsParams {
                m,
                log_inv_rate: 1,
                log_batch_size: 6,
                profile: LigeritoProfile::Fast,
                num_lanes: Some(t),
                merkle_hash: HashKind::Blake3,
            };
            let log_dim = params.log_dim();
            let d = 1usize << log_dim;
            let q_len = 1usize << params.log_msg_len();
            let mut q = vec![F128::ZERO; q_len];
            for lane in 0..t {
                let base = lane * d;
                for p in 0..d {
                    let x = ((lane as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((p as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    q[base + p] = F128::new(x, x.rotate_left(23) ^ 0xA5A5_5A5A);
                }
            }

            // Warmup (fills scratch pool with codeword buffer).
            let (cap_ref, pd_warm) = commit_lane_major(&q, &params);
            let cap0 = cap_ref.cap[0];
            drop(pd_warm);

            let mut commit_ms = Vec::with_capacity(iters);
            let mut fused_ntt_ms = Vec::with_capacity(iters);
            let mut fill_ms = Vec::with_capacity(iters);
            let mut ntt_ms = Vec::with_capacity(iters);
            let mut merkle_ms = Vec::with_capacity(iters);

            for _ in 0..iters {
                let t0 = Instant::now();
                let (c, pd) = commit_lane_major(&q, &params);
                commit_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                assert_eq!(c.cap[0], cap0);
                drop(pd);
            }

            for _ in 0..iters {
                let mut cw = take_f128(params.codeword_len_f128());
                let t0 = Instant::now();
                let ntt = AdditiveNttF128::standard(params.k_code());
                ntt.forward_transform_interleaved_from_lane_major_with(
                    &mut cw, &q, t, t, d, None,
                );
                fused_ntt_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                crate::scratch::give_f128(cw);
            }

            for _ in 0..iters {
                let mut cw = take_f128(params.codeword_len_f128());
                let t0 = Instant::now();
                replicate_lane_major_fill(&mut cw, &q, t, d);
                fill_ms.push(t0.elapsed().as_secs_f64() * 1e3);

                let t1 = Instant::now();
                let ntt = AdditiveNttF128::standard(params.k_code());
                ntt.forward_transform_interleaved_live_from_layer(&mut cw, t, t, params.log_inv_rate);
                ntt_ms.push(t1.elapsed().as_secs_f64() * 1e3);

                let t2 = Instant::now();
                let (c, pd) = commit_merkle(cw, &params);
                merkle_ms.push(t2.elapsed().as_secs_f64() * 1e3);
                assert_eq!(c.cap[0], cap0);
                drop(pd);
            }

            commit_ms.sort_by(|a, b| a.total_cmp(b));
            fused_ntt_ms.sort_by(|a, b| a.total_cmp(b));
            fill_ms.sort_by(|a, b| a.total_cmp(b));
            ntt_ms.sort_by(|a, b| a.total_cmp(b));
            merkle_ms.sort_by(|a, b| a.total_cmp(b));
            let mid = iters / 2;
            let cw_mib = (params.codeword_len_f128() * 16) as f64 / (1024.0 * 1024.0);
            println!(
                "m={m} t={t} cw={cw_mib:.1}MiB | commit_lane_major={:.2}ms | fused_fill+ntt={:.2}ms | staged: fill={:.2}ms ntt={:.2}ms merkle={:.2}ms (sum={:.2}ms) | cap0={:02x}{:02x}{:02x}{:02x}",
                commit_ms[mid],
                fused_ntt_ms[mid],
                fill_ms[mid],
                ntt_ms[mid],
                merkle_ms[mid],
                fill_ms[mid] + ntt_ms[mid] + merkle_ms[mid],
                cap0[0], cap0[1], cap0[2], cap0[3],
            );
        }
    }

    #[test]
    fn commit_lane_major_streaming_matches_non_streaming_bit_identical() {
        for &(m, log_inv_rate, log_batch_size, lane_opt) in &[
            (11usize, 1usize, 0usize, None),      // t = 1, n_leaves = 32
            (12, 1, 1, None),                     // t = 2
            (12, 1, 2, Some(3)),                  // t = 3 (rem = 3)
            (12, 1, 2, None),                     // t = 4
            (13, 1, 3, Some(7)),                  // t = 7 (n_leaves = 16)
            (14, 2, 3, None),                     // t = 8
            (16, 1, 4, None),                     // t = 16, n_leaves = 1024
            (16, 2, 5, Some(29)),                 // t = 29, n_leaves = 1024
            (16, 2, 6, Some(37)),                 // t = 37
            (16, 2, 6, Some(58)),                 // t = 58 (t % 4 == 2, production shape)
            (16, 2, 6, None),                     // t = 64 (full 64 lanes)
        ] {
            let params = PcsParams {
                m,
                log_inv_rate,
                log_batch_size,
                profile: LigeritoProfile::FastAffine,
                num_lanes: lane_opt,
                merkle_hash: HashKind::Blake3,
            };
            let t = params.num_ntts();
            let q_len = 1usize << params.log_msg_len();
            let d = q_len >> log_batch_size;
            for &live_lanes in &[0usize, (t / 2).max(1), t] {
                let mut q = vec![F128::ZERO; q_len];
                for lane in 0..live_lanes {
                    for p in 0..d {
                        let x = ((lane as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                            ^ ((p as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                            ^ 1;
                        q[lane * d + p] = F128::new(x, x.rotate_left(17) ^ 0x5A5A);
                    }
                }
                let (c_ref, pd_ref) = commit_lane_major(&q, &params);
                let (c_stream, pd_stream) = commit_lane_major_streaming(&q, &params);
                assert!(pd_stream.codeword.is_empty());
                assert_eq!(
                    c_stream.cap, c_ref.cap,
                    "cap diverged m={m} t={t} live={live_lanes}"
                );
                assert_eq!(
                    pd_stream.merkle_tree, pd_ref.merkle_tree,
                    "merkle_tree diverged m={m} t={t} live={live_lanes}"
                );
                if lane_opt.is_some() {
                    let q_live = &q[..t * d];
                    let (c_live, pd_live) = commit_lane_major(q_live, &params);
                    let (c_live_stream, pd_live_stream) =
                        commit_lane_major_streaming(q_live, &params);
                    assert_eq!(c_live.cap, c_ref.cap, "live-lane cap diverged");
                    assert_eq!(
                        pd_live.merkle_tree, pd_ref.merkle_tree,
                        "live-lane tree diverged"
                    );
                    assert_eq!(
                        c_live_stream.cap, c_ref.cap,
                        "live-lane streaming cap diverged"
                    );
                    assert_eq!(
                        pd_live_stream.merkle_tree, pd_ref.merkle_tree,
                        "live-lane streaming tree diverged"
                    );
                }
            }
        }
    }
}
