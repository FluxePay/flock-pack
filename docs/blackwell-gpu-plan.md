# Blackwell (`sm_120`) GPU Prover Plan for `flock-bn254` SnarkPack (`N = 65536`, `m = 36`, `FastAffine`)

**Base Commit:** `bcbf744` (`main`)
**Target Hardware (`us-east-2`):**
- Primary: `g7.2xlarge` (NVIDIA RTX PRO 4500 Blackwell `sm_120`, 32 GiB VRAM, 8 vCPU, 32 GiB host RAM)
- Secondary / Headroom: `g7e.2xlarge` (NVIDIA RTX PRO 6000 Blackwell `sm_120`, 96 GiB VRAM, 8 vCPU, 64 GiB host RAM)

---

## 1. Non-Negotiable Constraints & Acceptance Contracts

1. **Exact Verifier & Proof Format Compatibility:**
   - The GPU outer prover MUST produce `R1csProofCircuitMerged` proofs (`573,235 B` at `N = 65536`, `L = 1`, `m = 36`, `FastAffine`, `HashKind::Blake3`), serialized identically to `bincode::serialize(&(proof, commitment))` and accepted unmodified by the independent Rust CPU verifiers:
     - `CompiledTrace::verify` (`crates/flock-bn254/src/backend.rs`)
     - `CompiledCircuit::verify`, `validate_outer_proof`, `read_outer_proof` (`crates/flock-bn254/src/snarkpack/circuit.rs`)
     - Hostile checks in `crates/flock-bn254/tests/snarkpack_run.rs` and `tests/support/snarkpack_run/` (`hostile()` >=16 mutations + 3 trust API rejections + 2 reconstructed `wrong-{vk,srs}` checks).
2. **Soundness & Determinism:**
   - All **10 terminal equations** (`18` Miller terms) in `crates/flock-bn254/src/snarkpack/terminal.rs` (`assert_eq!(lhs.len(), 10); assert_eq!(pairs_count, 18);`) MUST hold.
   - Strict Proof-of-Work grinding across all 6 `PcsParams` grinding schedules plus Ligerito's per-level schedule (§2.4) MUST be preserved; zero weakened grinding (`FLOCK_NO_GRIND` guard intact) or skipped verifier checks.
   - Deterministic reproducibility: fixed witness/circuit/context (`L >= 0` via `trace_preflight_with_l`) produces valid proofs across repeated invocations, multiple circuits/SRS instances (no stale `std::once_flag` global single-circuit caching bugs), and `sp_reload`.
   - Zero custom environment-variable footguns required for correctness, verification, or memory safety.
3. **Non-`gpu` Isolation:**
   - Default CPU builds (`cargo build --release`, `cargo test` without `--features gpu`) MUST compile and behave identically to `bcbf744` with zero regressions, zero CUDA/nvcc dependencies, untouched CPU host-admission bounds (`trace_preflight_with_l` and `allocation_floor`), and zero behavioral drift in `flock-bn254`, `flock-prover`, `flock-core`, or `snarkpack`.
   - Existing `crates/flock-cuda-ffi/tests/gpu_roundtrip.rs` tests (`gpu_link_smoke`, `gpu_roundtrip_m22/32/33/34`, `gpu_debug_diff_m22/33/34`) MUST continue to pass alongside new `FastAffine` union-circuit tests (`gpu_union_roundtrip_m24..m36`).

---

## 2. Exact Gap Analysis: `cuda-ghash` / `flock-cuda-ffi` vs `flock-bn254` (`FastAffine` `m=36`)

`cuda-ghash/prove_ffi.cu` (`flock_cuda_prove_blake3`) implements an **older legacy single-table synthetic-BLAKE3 `R1csProofLigerito` prover** (`HashKind::Sha256` + `F256` Ligerito), whereas `flock-bn254` executes `prove_fast_ligerito_union_circuit_streaming` in `crates/flock-prover/src/prover.rs` over 32 heterogeneous Boolean tables + `Circuit` wiring (`R1csProofCircuitMerged`).

### 2.1 Protocol & Component Diff Matrix

| Subsystem | Legacy `cuda-ghash/` & `flock-cuda-ffi/` | Target `flock-bn254` / `flock-prover` / `flock-core` | Required Action |
|---|---|---|---|
| **Proof Type** | `R1csProofLigerito` (`prove_ffi.cu`) | `R1csProofCircuitMerged` (`crates/flock-core/src/proof.rs`) | New `flock_cuda_prove_union_circuit` FFI emitting full merged proof struct components |
| **Instance & Witness** | Single synthetic BLAKE3 table (`zc_mcol`/`zc_f8mul` via `std::once_flag`) | `UnionInstance` (`32` tables) + `Circuit` copy/wiring + dense `q` (`m >= 24`, `LigeritoProfile::FastAffine`) | Explicit `FlockUnionGpuContext*`; stream `d_q` (`7.50 GiB`) + 32 `SparseBinaryMatrix` CSRs (`~0.5 GiB`) |
| **Hash & Transcript** | SHA-256 `FsChallenger` (`challenger.hpp`), `merkle.cuh`, `pow_grind.cuh` | `FsChallenger` (`FsState::Blake3` default in `flock-transcript`), `Blake3MerkleHash` (`finalize_non_root`, `merge_subtrees_non_root`), BLAKE3 PoW | Implement **BLAKE3** Merkle, BLAKE3 PoW kernel, and exact `FsChallenger` transcript domain separation |
| **PCS Profile** | `F256` split ladder (`ligerito_f256.cuh`) | `PcsParams::ligerito_prover_config()` -> `affine_ladder_for(FastAffine, 29, 6)` (`rates = &[1,3,5,7,9]`, 5 levels) | Port `FastAffine` (`F128` affine ladder, `dense_log = 29`, `log_batch_size = 6`) + 4-lane streaming L0 commit |
| **L0 Codeword & Opening** | Materializes full codeword on device | `commit_lane_major_streaming` (`log_dim = 23`, `num_lanes = 60`, 4-lane tiled encode) + `eval_positions_from_lane_major` | 4-lane tiled additive NTT (`1.00 GiB`) fused with incremental BLAKE3 CV leaf hash; pruned L0 query recomputation |
| **Zerocheck (`m_bool = 39`)** | Single-table synthetic `zerocheck_tail.cuh` | Sparse multi-table zerocheck (`K_SKIP = 6`, `|Lambda| = 64`, `N_INNER = 7`), `PaddingSpec` / `LiveLayout` live intervals, streaming `(q, a, b)` | Compute `(a_tile, b_tile)` on GPU from `d_q` using `A_0, B_0` CSR descriptors (§2.3) + sparse `LiveLayout` zerocheck |
| **Lincheck (`m_bool = 39`)** | Single-table CSC `lincheck.cuh` | `lincheck::UnionLincheckSlot::prove_union_from_dense_q_with_grinding` + `s_hat_v_ab` + conditional `bank_c` | GPU virtual multi-table lincheck + `s_hat_v_ab` matching `flock-core/src/lincheck/union.rs` |
| **Wiring (`mu = 29`)** | Absent | `prove_wiring_from_dense_with_grinding` (`product_gkr`, `copy_cells = 2^29`) inside `fork(b"flock-par-wiring-v1")` -> `merge_child` | GPU `product_gkr` over `mu = 29` with fused leaf-to-`V_{28}` pass (`8.0 GiB` instead of `16.0 GiB`) |
| **Merged Open (`dense_log = 29`)** | Ligerito `F256` open | `open_batch_merged` (`pcs.rs:2451-2588`): `merged_sumcheck_rounds_virtual` **after** `lincheck` + `wiring`, then `fork(b"flock-par-assist-v1")` (`prove_multipoint_twisted_with_grinding` \|\| `prove_affine_l0`) -> `merge_child` | GPU `merged_sumcheck_rounds_virtual` over `[ab, c]` + `packed_direct`, `prove_multipoint_twisted_with_grinding`, and `prove_affine_l0` preserving exact `flock-par-assist-v1` fork/merge transcript |
| **BN254 (`snarkpack`)** | CPU-only | `snarkpack` (`Pass 1/2` Miller loops, GLV `scale_g2` & `wkey.scale`, `GIPA` 16 rounds, 2x KZG MSM len `65536`) | GPU-accelerate BN254 `G1`/`G2` MSM + GLV + Miller loops in M5 to eliminate 8-vCPU `~14–18 s` bottleneck |

### 2.2 Exact Reference Geometry (`N = 65536`, `L = 1`, `m = 36`) & Round 5 CPU Baselines

- **Circuit Dimensions:** `n = 65536`, `capacity = 524288` (`nu = 19`), `public_words = 262144`, `operations = 2209621`.
- **Witness & Polynomial:** `dense_words = 499,468,995` (`7.4426 GiB`), `committed_words = 536,870,912` (`2^29`, `dense_m = 36`, `dense_log = log_msg_len = 29`), `padded_bits = 549,755,813,888` (`m_bool = 39`).
- **Wiring (`product_gkr`):** `copy_cells = 536,870,912` (`mu = 29`), `copy_classes = 12,401,327`, `wired_cells = 39,786,806`.
- **PCS (`FastAffine`, `(Fast, 29, 6)` via `PcsParams::ligerito_prover_config()`):**
  - `log_batch_size = 6`, `log_dim = 23` (`D = 2^23`), `num_lanes = ceil(499,468,995 / 2^23) = 60`.
  - `q_len = 60 * 2^23 = 503,316,480` `F128` = **`8,053,063,680 B` (`7.500 GiB`)**.
  - `k_code[0] = 24` -> `n_leaves = 2^24 = 16,777,216`, leaf payload = `60 * 16 B = 960 B`; Merkle tree (`Blake3MerkleHash`) = **`1.000 GiB`**.
  - `affine_ladder_for(FastAffine, 29, 6)` (`crates/flock-core/src/pcs/ligerito/affine.rs:506-510, 555-655`) constructs the **5-level** ladder:
    - `rates = &[1, 3, 5, 7, 9]`, `recursive_steps = 4`, `ks = [4, 4, 4, 4]`, `fold_grinding_bits = &[4, 5, 5, 5, 5]`.
    - Level shapes L0..L4: `(6, 23), (4, 19), (4, 15), (4, 11), (4, 7)`.
    - `queries`, `grinding_bits[..5]`, and `ood_samples[..5]` are sliced/taken from `split` (`prover_config_for(29, 6, Fast)`), while `claim_batch_grinding_bits` and `consistency_batch_grinding_bits` are recomputed per level by `algebraic_grinding_schedule(rates[li], Some(LADDER_ETA), queries[li])`.
- **Proof Size:** `outer_bytes = 573,235 B`.

| Round 5 CPU Metric | `final-32t` | `final-64t` (median) | Target for 8-vCPU GPU Host |
|---|---|---|---|
| `outer_ns` | `6.403 s` | `3.748 s` (`3.752 s`) | `< 0.5–1.0 s` |
| `native_ns` | `4.597 s` | `2.615 s` (`2.467 s`) | `< 1.5 s` (M5 GPU BN254) |
| `population_ns` | `681.8 ms` | `696 ms` | `~2.0–2.5 s` on 8 vCPU |
| `joint_ns` | `11.832 s` | `7.154 s` | `joint_ns << 3.7 s` |
| `memory.peak` | `31.964 GiB` | `33.319 GiB` | `<= 18.3 GiB` host (`g7.2xlarge` `sp_batch`) |

### 2.3 Zerocheck `(a, b)` Tile Generation Decision (`backend.rs:3404-3595`)
- Running CPU `CompiledTraceAbStream` on an 8-vCPU host and streaming H2D would serialize on CPU (`~3–5 s`) and defeat `< 0.8 s` `outer_ns`.
- **Selected GPU Design:** Upload the 32 tables' `SparseBinaryMatrix` base descriptors `(A_0, B_0)` per `TableType` as compact `u32` CSR indices once at `FlockUnionGpuContext` creation (`< 0.5 GiB` total VRAM). During `zerocheck`, GPU kernels gather live `z` bits directly from `d_q` (`7.50 GiB` already resident on GPU) in `BatchMajor` tiles, evaluate `(a_tile, b_tile)` (`A_0 * z`, `B_0 * z`) on the fly in registers/tile buffers (`~1.5 GiB` scratch), and immediately execute the sparse `LiveLayout` zerocheck sumcheck. CPU `CompiledTraceAbStream` remains the bit-exact verification oracle in M3 unit tests.

### 2.4 Domain Split & All 6 `PcsParams` Grinding Schedules
- **Domain Split:**
  - `zerocheck` & `lincheck` (Boolean PIOP): domain `m_bool = 39` (`padded_bits = 2^39`; `K_SKIP = 6`, `nu = 19` batch dims).
  - `wiring` (`product_gkr`): domain `mu = 29` (`copy_cells = 2^29 = 536,870,912`).
  - `open_batch_merged` & `FastAffine` PCS commit/open: packed witness domain `dense_log = log_msg_len = 29` (`committed_words = 2^29`).
- **All 6 `PcsParams` Grinding Schedules (`crates/flock-core/src/pcs/commit.rs:102-181`):**
  1. `zerocheck_grinding()` -> `ZerocheckGrinding::per_challenge_128()`
  2. `lincheck_grinding()` -> `LincheckGrinding::per_challenge_128()`
  3. `element_grinding()` -> `Grinding::per_challenge_128()` (retained in ABI)
  4. `opening_grinding()` -> `OpeningGrinding::per_challenge_128()` (`ring_switch_bits`, `claim_batch_bits`, `merged_round_bits`, `multipoint`)
  5. `product_gkr_grinding()` -> `BatchedGrinding::per_challenge_128()`
  6. `matrix_fold_grinding()` -> `FoldGrinding::per_challenge_128()`
  Plus Ligerito's `ProverConfig` per-level schedules (`grinding_bits`, `fold_grinding_bits`, `claim_batch_grinding_bits`, `consistency_batch_grinding_bits`). All PoW nonces MUST be mined with BLAKE3 matching CPU `FsChallenger`.

---

## 3. Memory Architecture: `g7.2xlarge` (32 GiB VRAM / 32 GiB Host RAM) & `g7e.2xlarge`

### 3.1 Host RAM & `#[cfg(feature = "gpu")]` Host-Admission Bounds (`circuit.rs`, `resource.rs`)
- Leave non-`gpu` (`!cfg!(feature = "gpu")`) `trace_preflight_with_l` and `allocation_floor` **100% unchanged**.
- Under `#[cfg(feature = "gpu")]` (M4), provide GPU-accurate host-resident bounds in `crates/flock-bn254/src/snarkpack/circuit.rs`:
  - Host only retains `Trace` + `WitnessFiller` + chunked/staged `q` (`<= 8.0 GiB` or `<= 1.0 GiB` pinned streaming staging) — never `generic (a, b)`, `merkle_tree`, `codeword`, or `product_gkr` on host.
  - Size GPU `trace_preflight_with_l` (`~10–12 GiB` at `n = 65536, l = 1`) and GPU `allocation_floor` (`<= 10.0 GiB`) so both `g7.2xlarge` (`~18.3 GiB` cap) and `g7e.2xlarge` pass `EnforcedAttempt` while still strictly enforcing cgroup v2 (`HOST_RESERVE = 8 GiB`, `memory.swap.current == 0`, `direct_unconfined_execution_rejects`).

### 3.2 GPU VRAM Budget (`32 GiB` Ceiling on `g7.2xlarge`)
At `m = 36` (`N = 65536`), persistent & peak VRAM stay within **`~18.5–21.5 GiB`** (`> 10 GiB` safety margin under `32 GiB`):
1. **Persistent Inner-Prover Buffers (`~9.00 GiB`):** `d_q` (`7.50 GiB`) + `d_merkle_tree` (`1.00 GiB`) + 32 `SparseBinaryMatrix` `(A_0, B_0)` CSRs (`~0.50 GiB`).
2. **Phase 1 — 4-Lane Streaming L0 Commit (Peak `~10.5 GiB`):** `15` passes of `4` lanes (`1.00 GiB` codeword tile) -> incremental BLAKE3 CV state (`16,777,216 * 32 B = 0.50 GiB`) -> finalize into `d_merkle_tree` (`1.00 GiB`).
3. **Phase 2 — Sparse Multi-Table `zerocheck` + `lincheck` (Peak `~12.5 GiB`):** GPU computes `(a_tile, b_tile)` from `d_q` + CSRs into `~1.5–2.0 GiB` tile scratch; `LiveLayout` intervals skip zero padding; `lincheck` + `s_hat_v_ab` fold into `< 1.0 GiB`.
4. **Phase 3 — `wiring` (`product_gkr`, `mu = 29`, sequential on GPU) (Peak `~19.0–20.5 GiB`):** Compute `V_{29}` leaves on the fly from `d_q` + `u32` `sigma`/`copy_classes` (`2.00 GiB`), fused directly into `V_{28}` (`8.00 GiB` max, shrinking `4.0 -> 2.0 ... GiB` per layer). Free `sigma`/`V` scratch before Phase 4.
5. **Phase 4 — `open_batch_merged` (`merged_sumcheck_rounds_virtual` + `flock-par-assist-v1` + `prove_affine_l0`) (Peak `~11–13 GiB`):** Pruned query recomputation evaluates only `244` L0 queries directly from `d_q` + affine basis.

---

## 4. Blackwell (`sm_120`) CUDA 13.3 Porting Details

1. **Toolchain & Single-Archive Linkage (`-rdc=true`):**
   - `cuda-nvcc-13-3` + `cuda-cudart-dev-13-3` (`sm_120` `clmad` PTX ISA 9.3).
   - `cuda-ghash/Makefile`: `NVCCFLAGS = -O3 -gencode arch=compute_120,code=$(ARCH) -lineinfo -std=c++17` (`ARCH ?= sm_120`).
   - `crates/flock-cuda-ffi/build.rs`: multi-TU `-rdc=true` (`nvcc -dc` + `nvcc -dlink` -> `libflock_cuda_prover.a`) across `prove_ffi.cu`, `fast_affine_pcs.cu`, `union_prove_ffi.cu`, `bn254_msm_pairing.cu`.
   - `crates/snarkpack-native/Cargo.toml` (`package = "snarkpack"`) & `crates/flock-bn254/Cargo.toml`: share `flock-cuda-ffi/gpu` without duplicate CUDA static-lib linkage.
2. **Microarchitecture & Context Lifecycle:**
   - Reuse `cuda-ghash/f128.cuh` PTX ISA 9.3 `clmad.lo.u64`/`clmad.hi.u64` (`SASS CLMAD.LO/HI` on `sm_120`).
   - Bank-conflict-free shared-memory layouts for BLAKE3 (`16x32-bit` state, `rotr32` via `__funnelshift_r`).
   - Explicit opaque `FlockUnionGpuContext*` created per `CompiledTrace`/circuit and freed via `flock_cuda_union_ctx_free` (zero `std::once_flag` global single-circuit caching).

---

## 5. Milestones (M1–M6)

- **M1:** Frozen C ABI (`cuda-ghash/union_ffi.h`, `crates/flock-cuda-ffi/src/union_ffi.rs`), `-rdc=true` multi-TU build (`crates/flock-cuda-ffi/build.rs`), `blake3_merkle.cuh`, `blake3_pow.cuh`, `blake3_challenger.hpp`, `test_blake3_merkle.cu`, `test_blake3_pow.cu`, `Makefile`.
- **M2:** `FastAffine` PCS (`fast_affine_ntt.cuh`, `fast_affine_pcs.cu`, `test_fast_affine_pcs.cu`).
- **M3:** GPU CSR `(a, b)` `zerocheck`, `lincheck`, `product_gkr`, `open_batch_merged`, `union_prove_ffi.cu`, `test_union_subprotocols.cu`.
- **M4:** `flock-bn254` integration (`m >= 24` guard), `#[cfg(feature = "gpu")]` admission bounds, `gpu_union_roundtrip_m24..m36`, `snarkpack_run` soundness gate.
- **M5:** `snarkpack` (`snarkpack-native`) GPU acceleration (BN254 `G1`/`G2` MSM + GLV + Miller loops).
- **M6:** Dedicated GPU benchmark scripts (`phase_gpu.py`, `bench_gpu.py`), `g7.2xlarge`/`g7e.2xlarge` `N=65536` campaign, `.github/workflows/cuda.yml`, R2 ponytail review, EC2 teardown.
