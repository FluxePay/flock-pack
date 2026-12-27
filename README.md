# Flock

A Rust implementation of the **Flock** proving system: a prover and verifier for
R1CS-over-GF(2) statements, built on a zerocheck + lincheck PIOP with a
multilinear PCS (Ligerito) over the binary field F₂₁₂₈. Tuned for
Apple silicon (M-series) and AVX2/AVX-512 + VPCLMULQDQ x86-64 CPUs.

It ships end-to-end provers for batched hash statements (BLAKE3 and SHA-256
compressions), a recursion tower that folds proofs into proofs, and a BN254
Groth16 / SnarkPack proof-aggregation verifier circuit.

## Layout

The workspace contains these crates:

- **`crates/flock-field`** — binary field types and architecture-specific field kernels.
- **`crates/flock-hash`** — shared hash types and compression primitives.
- **`crates/flock-transcript`** — Fiat-Shamir challengers and transcript recording.
- **`crates/flock-merkle`** — generic Merkle construction and optimized hash kernels.
- **`crates/flock-multilinear`** — field-generic multilinear evaluation,
  equality tables, and folds. Index order is an explicit API parameter.
- **`crates/flock-parallel`** — the shared all-core rayon pool.
- **`crates/flock-core`** — the protocol library and verifier.
  It contains the NTT, PIOPs, PCS, and R1CS machinery.
- **`crates/flock-prover`** — the end-to-end prover: prove orchestration, the
  hash R1CS encoders, the Merkle-path statements, and the recursion tower.
  Depends on `flock-core` and re-exports it.
- **`crates/snarkpack-native`** — native BN254 SnarkPack (TIPP/MIPP + GIPA +
  KZG) Groth16 proof aggregator and verifier, with BN254-specialized x86-64
  field, GLV, MSM, and multi-Miller pairing kernels.
- **`crates/flock-bn254`** — BN254 Groth16 and SnarkPack aggregate verifier
  circuits compiled into Flock R1CS-over-GF(2), producing a single compact Flock
  outer proof over batches of up to 65,536 Groth16 proofs.
- **`crates/flock-lnps-agg`**: Post-quantum lattice aggregation outer verifier
  circuit compiled into Flock R1CS-over-GF(2), verifying in-flight Akita batch
  proofs over up to 65,536 lattice-based client proofs and providing a general
  GF(2) circuit substrate for composing state transition functions (STFs).
- **`crates/flock-cuda-ffi`** — the optional interface to CUDA prover kernels.

Architecture-specific field and Merkle kernels live in their owning crates.
Other protocol kernels remain in `flock-core`. Portable fallbacks support other targets.

## Build

```sh
cargo build --release
cargo test --release
```

Requires a recent stable Rust toolchain (edition 2024). Optimized kernels target
ARM64 NEON and x86-64 AVX2/AVX-512 + VPCLMULQDQ (+ BMI2/ADX for BN254 native
field arithmetic), with portable fallbacks for other targets.

## BN254 & SnarkPack Groth16 Aggregation

Flock includes a two-stage BN254 Groth16 aggregation pipeline built from
`crates/snarkpack-native` and `crates/flock-bn254`:

1. **Native SnarkPack Aggregation (`crates/snarkpack-native`)** — Aggregates `N`
   BN254 Groth16 proofs (`N = 2^k`, up to `65,536`) into a logarithmic-size
   SnarkPack TIPP/MIPP + GIPA + KZG proof. On x86-64 it uses BMI2+ADX
   interleaved-CIOS Montgomery/dot-product kernels for `Fq`, fused
   step-streaming multi-Miller loops, 2D/4D GLV scalar multiplication on
   `G1`/`G2`, signed w-NAF MSM, and an exact `GT` r-torsion subgroup check.
2. **Outer Flock Verifier Circuit (`crates/flock-bn254`)** — Verifies the
   aggregated SnarkPack proof (plus the weighted public-input accumulation and
   exact canonicality, curve, `G2` subgroup, `GT` membership, and pairing checks)
   inside a Flock R1CS-over-GF(2) circuit and emits a single outer Flock proof.
   The circuit uses fused `Fp2`/`Fp6`/`Fp12` tower relations, 16-way word
   selection (`Select16`), constrained BLAKE3 Fiat-Shamir transcripts, an AVX2
   register-allocated boolean witness evaluator, and the `FastAffine` F₁₂₈
   Ligerito inner-open PCS profile for large domains (`m = 24..=44`).

See [`crates/flock-bn254/README.md`](crates/flock-bn254/README.md) for circuit
specification details, transcript layout, and Linux cgroup containment controls.

### Building & Testing BN254 / SnarkPack

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --release -p snarkpack
RUSTFLAGS="-C target-cpu=native" cargo test --release -p flock-bn254
```

Parallelism uses Rayon's default pool (all available logical CPUs) unless
`RAYON_NUM_THREADS` is explicitly set to bound worker count.

### BN254 SnarkPack Aggregation Benchmarks (N = 65,536 Groth16 Proofs)

End-to-end joint proving (native SnarkPack aggregation + BN254 witness
generation + outer Flock proof generation and verification) for **N = 65,536**
ordinary BN254 Groth16 proofs (`m = 37`, `Q = 2^30` committed F₁₂₈ words,
`D = 969,635,389` dense words, strict 128-bit PoW grinding enabled):

- **Hardware:** AWS `r6a.32xlarge` (AMD EPYC 7R13 Zen 3, 64 physical cores /
  128 vCPUs, 1 TiB RAM, Linux x86-64)
- **Build:** `cargo test --release` with `-C target-cpu=native`
  (AVX2 + VPCLMULQDQ + BMI2 + ADX, release ThinLTO)
- **Methodology:** Median of 3 timed proofs after 1 verified warm-up proof,
  executed under enforced Linux systemd cgroup v2 accounting (`memory.peak`,
  zero swap). Every proof is verified; the 32-core full verification gate also
  runs independent replay with 16 hostile proof mutations per sample plus
  wrong-SRS and wrong-VK rejection checks.

| Configuration | Joint Median (s) | Timed Samples (s) | Native SnarkPack (s) | Witness Gen (`pop / pack`) (s) | Outer Flock Prover (s) | Effective Throughput | Peak RAM (`memory.peak`) | Outer Proof Size |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **32 physical cores** (`RAYON_NUM_THREADS=32`) | **13.79 s** | `13.70, 13.79, 14.05` | 4.63 s | 1.26 s (`0.82 / 0.41`) | 7.89 s | ~4,750 proofs/s | **167.0 GiB** | **591,707 B** (577.8 KiB) |
| **32 physical cores** (full independent-replay gate) | **14.02 s** | `13.82, 14.20, 14.02` | 4.62 s | 1.25 s (`0.82 / 0.41`) | 8.18 s | ~4,675 proofs/s | **167.0 GiB** | **591,707 B** (577.8 KiB) |
| **64 physical cores** (`RAYON_NUM_THREADS=64`) | **10.19 s** | `10.00, 10.19, 10.20` | 2.43 s | 1.18 s (`0.82 / 0.33`) | 6.57 s | ~6,430 proofs/s | **167.4 GiB** | **591,707 B** (577.8 KiB) |

> **Security profile note:** At `m = 37`, the outer PCS uses the `FastAffine`
> F₁₂₈ Ligerito profile (certified at 128-bit security for `m = 24..=44` via
> `scripts/affine_fold_params.py` Lemma 3.1; see `docs/affine-fold-f128.tex` for
> open formalization items on Lemma 2 subfield challenges and combined
> agreement-loss + OOD list-reduction accounting).

## Post-Quantum Lattice & Akita Aggregation

Flock also includes a post-quantum end-to-end aggregation pipeline
(`crates/flock-lnps-agg`) that wraps batches of lattice-based client proofs
into a single compact Flock outer proof while leaving a general-purpose
R1CS-over-GF(2) circuit layer for block-level state transitions:

1. **End-Client Lattice Proofs (`ClientPqProof`):** Individual client proofs
   are post-quantum lattice proofs over the cyclotomic ring
   `R_p = Z_p[X]/(X^64 + 1)` (`p = 2^64 - 59`, quadratic extension
   `F_{p^2} = F_p[V]/(V^2 - 2)`), combining local ring-folding with
   zero-knowledge LNPS masking (`~75.4 KiB` / median `77,223 B` per client
   proof).
2. **In-Flight Aggregation via Akita (Stage A):** Aggregates `N` lattice-based
   client proofs (`N = 2^k`, up to `65,536`) in flight into a single succinct
   Akita proof (`341,859 B` / `333.8 KiB` at `N = 65,536`). Akita folds all
   `N` client ring equations, norm bounds, local folding commitments, and
   Poseidon2 Fiat-Shamir transcripts into one non-ZK lattice aggregate,
   avoiding the cost of checking `N` individual client proofs directly inside
   the binary-field outer circuit.
3. **Outer Flock Verifier & STF Layer (`crates/flock-lnps-agg`, Stage B):**
   Verifies the in-flight Akita aggregate proof and public-input bindings inside
   a Flock R1CS-over-GF(2) circuit using specialized `Fp64` (`p = 2^64 - 59`),
   `Fp64Ext2`, `Keccak-f[1600]`, `BLAKE3`, and `F128` typed boolean tables and
   the `FastAffine` F₁₂₈ Ligerito PCS profile (`m = 34`, `Q = 2^27` committed
   F₁₂₈ words, `D = 128,211,566` dense words at `N = 65,536`), emitting a
   single **`552,827 B`** (`539.9 KiB`) outer proof. Because the outer proof is
   a general Flock GF(2) circuit rather than a fixed-function algebraic
   aggregator, arbitrary **State Transition Function (STF)** logic (such as
   Merkle state-tree updates, nullifier set transitions, balance/fee
   accounting, and recursive Ligerito IVC block composition) can be attached
   directly over the verified aggregated client proofs in the same outer proof.

### Building & Testing Post-Quantum Lattice Aggregation

```sh
# CPU-only build & end-to-end N = 65,536 benchmark
# (on Zen 4 CPUs, pass -C target-feature=-avx512f alongside -C target-cpu=native)
RUSTFLAGS="-C target-cpu=native" cargo build --release -p flock-lnps-agg --example e2e_pipeline
MIMALLOC_PURGE_DELAY=-1 ./target/release/examples/e2e_pipeline 65536 --cpu --iters 3

# Full CUDA GPU pipeline (in-flight Akita CUDA + Flock CUDA outer prover)
cargo build --release -p flock-lnps-agg --features cuda-e2e --example e2e_pipeline
MIMALLOC_PURGE_DELAY=-1 ./target/release/examples/e2e_pipeline 65536 --gpu --iters 3
```

Parallelism uses Rayon's default pool unless `RAYON_NUM_THREADS` is set. Both
CPU and GPU routes are explicit (`--cpu` / `--gpu`) with no silent fallback
between backends.

### Post-Quantum Aggregation Benchmarks (CPU, N = 65,536 Lattice Client Proofs)

End-to-end per-batch proving (in-flight Akita aggregation + outer Flock witness
generation, packing, and proving) for **N = 65,536** lattice-based client
proofs (`m = 34`, `Q = 2^27` committed F₁₂₈ words, `D = 128,211,566` dense
words):

- **Hardware:** AWS `r7a.16xlarge` (AMD EPYC 9R14 Zen 4, 64 physical cores /
  64 vCPUs, 493 GiB RAM, Linux x86-64, zero swap)
- **Build:** `cargo build --release` with
  `-C target-cpu=native -C target-feature=-avx512f`
  (AVX2 + VPCLMULQDQ + BMI2 + ADX + VAES + GFNI + SHA-NI, release ThinLTO,
  `mimalloc` with `MIMALLOC_PURGE_DELAY=-1`)
- **Methodology:** Steady-state per-batch E2E after 1 verified warm-up
  iteration, excluding one-time setup (public parameters and batch-invariant
  circuit compilation) and pre-batch client admission (`~1.9-2.0 s` to verify
  all 65,536 client proofs). Every Akita and outer Flock proof is verified;
  outer verification completes in `0.12 s` on CPU.

| Configuration | Per-Batch E2E (s) | In-Flight Akita (s) | Outer Witness (s) | Outer Flock Prover (s) | Effective Throughput | Peak RAM | Outer Proof Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| **32 physical cores** (`RAYON_NUM_THREADS=32`) | **59.97 s** | 57.91 s | 0.19 s | 1.87 s | ~1,093 proofs/s | **77.9 GiB** | **552,827 B** (539.9 KiB) |
| **64 physical cores** (`RAYON_NUM_THREADS=64`) | **38.31 s** | 36.62 s | 0.16 s | 1.53 s | ~1,711 proofs/s | **81.1 GiB** | **552,827 B** (539.9 KiB) |

> **CPU profile note:** On 64 physical cores, the outer Flock GF(2) prover
> completes in **1.53 s** (`m = 34`, ~4.3× faster than the `m = 37` BN254
> Groth16 outer prover on CPU), while in-flight Akita spends `2.30 s` in
> commitments, `32.14 s` in batch statement sumchecks, and `1.63 s` in the
> 8-level PCS open.

### Post-Quantum Aggregation Benchmarks (GPU & Speedup vs. CPU)

Full CUDA pipeline (`--features cuda-e2e`: GPU in-flight Akita aggregation +
GPU outer Flock prover, overlapping initial outer witness construction with the
final GPU Akita opening step):

- **Hardware:** AWS `g7e.2xlarge` (1× NVIDIA RTX PRO 6000 Blackwell `sm_120`,
  96 GiB VRAM, 8 vCPUs, 62 GiB host RAM, Linux x86-64)
- **Build:** `cargo build --release -p flock-lnps-agg --features cuda-e2e --example e2e_pipeline`
  (`mimalloc` with `MIMALLOC_PURGE_DELAY=-1`)
- **Methodology:** Steady-state per-batch E2E after 1 verified warm-up
  iteration (`1.965 s` at `N = 65,536`), excluding one-time setup and pre-batch
  admission. GPU memory footprint at `N = 65,536` is `17.4 GiB` peak VRAM and
  `21.5 GiB` peak host RAM; outer verification runs on CPU in `77 ms` with the
  same `552,827 B` (`539.9 KiB`) proof size.

#### N = 65,536 Full GPU Pipeline & Relative Speedup

| Stage | 32-Core CPU (`r7a.16xlarge`) | 64-Core CPU (`r7a.16xlarge`) | 1× GPU (`g7e.2xlarge`) | Speedup vs. 32T | Speedup vs. 64T |
|---|---:|---:|---:|---:|---:|
| **In-Flight Akita** | 57.91 s | 36.62 s | **1.61 s** | **35.9×** | **22.7×** |
| **Outer Flock (Witness + Prover)** | 2.06 s | 1.69 s | **0.35 s** | **5.8×** | **4.8×** |
| **Per-Batch E2E Total** | **59.97 s** | **38.31 s** | **1.97 s** | **30.5×** | **19.5×** |
| **Effective Throughput** | ~1,093 proofs/s | ~1,711 proofs/s | **33,344 proofs/s** | **30.5×** | **19.5×** |

#### Batch-Size Scaling (CPU vs. GPU)

| Batch Size (`N`) | 64-Core CPU E2E | 1× GPU E2E | GPU Throughput | GPU Speedup | Outer Proof Size |
|---:|---:|---:|---:|---:|---:|
| **64** | 1.93 s | **0.38 s** | 168 proofs/s | **5.1×** | 473,459 B |
| **4,096** | 5.20 s | **0.58 s** | 7,098 proofs/s | **9.0×** | 509,883 B |
| **65,536** | 38.31 s | **1.97 s** | **33,344 proofs/s** | **19.5×** | 552,827 B |

> **Security profile note:** At `m = 34`, the outer PCS uses the same
> `FastAffine` F₁₂₈ Ligerito profile certified at 128-bit security for
> `m = 24..=44`. On `g7e.2xlarge`, the CUDA backend achieves `33,344 proofs/s`
> at `N = 65,536` (~5.2× higher throughput than the 64-core CPU BN254 Groth16
> pipeline above) while producing a smaller outer proof (`539.9 KiB` vs.
> `577.8 KiB`) and requiring `17.4 GiB` VRAM / `21.5 GiB` peak host RAM.

## Benchmarks

Hash proving throughput on an **AMD Ryzen Threadripper 7970X** (32 physical
cores / 64 hardware threads, 256 GB RAM), measured on Linux x86-64 on
2026-07-17. The build uses `-C target-cpu=native`; the active optimized path is
**AVX-512 + VPCLMULQDQ** (the CPU also supports AVX and AVX2). Multi-threaded
runs use the 32 physical cores, without SMT.

Throughput in thousands of hashes per second (`k hashes/s`; higher is better):

| Hash | Batch | 1T | 32T |
|---|---:|---:|---:|
| SHA-256 | 1024 | 30.2 | 85.0 |
| SHA-256 | 4096 | 33.5 | 145.1 |
| SHA-256 | 16384 | 32.3 | 240.3 |
| SHA-256 | 65536 | 32.0 | 271.3 |
| SHA-256 | 262144 | 31.0 | 305.3 |
| BLAKE3 | 1024 | 34.1 | 109.0 |
| BLAKE3 | 4096 | 54.0 | 227.1 |
| BLAKE3 | 16384 | 62.7 | 411.7 |
| BLAKE3 | 65536 | 64.8 | 540.4 |
| BLAKE3 | 262144 | 64.8 | 629.8 |

The figures measure the full default Ligerito `prove_fast` path, including
witness generation and proof construction. SHA-256 and BLAKE3 count compression
functions. “Batch” is the number of
independent hash operations proved together. Each value is the best of three
measured proofs after one untimed warm-up; the warm-up proof is also verified.
The SHA-256 and
BLAKE3 encoders have shrunk substantially since this table was measured
(2026-08-14 zk.golf-derived fused adders), so current numbers run higher —
regenerate before quoting.

Regenerate the complete table with:

```sh
benchmarks/bench_hash_throughput.sh
```

Override `LOG2S`, `RUNS`, or `MT_THREADS` to change the batches, trial count,
or multi-threaded pool size. There are no Criterion harnesses; each Rust bench
is a no-harness binary that prints its own results. Run an individual bench
with:

```sh
cargo bench --bench blake3_proof
cargo bench --bench e2e_zerocheck
```

Always run benches **one at a time** — concurrent benches contend for cache,
memory bandwidth, and thermal headroom on a single chip. See
[`benchmarks/BENCHMARKS.md`](benchmarks/BENCHMARKS.md) for the full set and the
competitor comparisons.

## Acknowledgments and third-party code

Flock incorporates code from the projects below; see the individual file
headers for the exact upstream paths and copyright notices. Both projects are
dual-licensed under Apache-2.0 OR MIT, matching Flock's own license.

**[binius64](https://github.com/binius-zk/binius64)** — Irreducible's
binary-tower field framework; the basis for our F₁₂₈ / ring-switch design.
Dual-licensed Apache-2.0 OR MIT; Copyright 2025 The Binius Developers and
Irreducible, Inc. Derived files:

- `crates/flock-field/src/phi8.rs` — `PHI_8_TABLE`, a verbatim copy from
  `crates/field/src/ghash.rs`.
- `crates/flock-field/src/gf2_128.rs` — the default `Mul`
  (`ghash_mul_binius`) ports `mul_clmul` from
  `crates/field/src/arch/shared/ghash.rs`.
- `crates/flock-field/src/gf2_8.rs` — the NEON 16-wide multiplier
  (`gf8_mul_vec16` / `gf8_reduce_vec16`) ports `packed_aes_16x8b_multiply` from
  `crates/field/src/arch/aarch64/simd_arithmetic.rs`.
- `crates/flock-core/src/ntt/additive_ntt_f128.rs` — algorithm skeleton
  (iterative LCH NTT, neighbors-last ordering) derived from
  `NeighborsLastReference` in `crates/math/src/ntt/reference.rs`; the
  interleaved SoA layout, fused 2-layer butterfly, and parallelization are
  original to Flock.
- `crates/flock-core/src/pcs/tensor_algebra.rs` — port of
  `crates/math/src/tensor_algebra.rs`, specialized to `F = F_2`, `FE = F_{2^128}`.
- `crates/flock-core/src/pcs/ring_switch.rs` — the verifier's polylog
  `eval_rs_eq` helper ports `crates/verifier/src/ring_switch.rs`; the rest of
  the module is original to Flock.

**[bolt-rs](https://github.com/bcc-research/bolt-rs)** — BCC Research's Ligerito
implementation; reference for our integrated Ligerito PCS backend.
Dual-licensed MIT OR Apache-2.0; Copyright (c) 2026 Bain Capital Crypto, LP and
Ron Rothblum. Derived files:

- `crates/flock-core/src/pcs/ligerito.rs` — port of `ligerito_recursive.rs` onto
  Flock primitives.

**[snarkpack](https://github.com/nikkolasg/snarkpack)** — Arkworks port of
[SnarkPack](https://eprint.iacr.org/2021/529.pdf) Groth16 proof aggregation
(derived from the bellperson/Filecoin implementation and arkworks IPP).
Dual-licensed MIT OR Apache-2.0. Derived crate:

- `crates/snarkpack-native` — adapted and specialized for BN254 aggregation.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
