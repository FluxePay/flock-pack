// Clean C ABI for Blackwell (sm_120) GPU BN254 MSM, GLV scaling/folding,
// and batched multi-Miller loops (`snarkpack` / `snarkpack-native`).
//
// Representations match `ark_bn254` 0.4.x:
//   * `Bn254Fp`: Montgomery form with R = 2^256 mod q (4 x uint64_t LE).
//   * `Bn254Fr`: 4 x uint64_t LE; canonical if `scalars_are_mont == 0`,
//     Montgomery (R = 2^256 mod r) if `scalars_are_mont != 0`.
//   * `Bn254Fp2`, `Bn254Fp6`, `Bn254Fp12`: tower extensions matching
//     `u^2 = -1`, `v^3 = 9 + u`, `w^2 = v`.
//   * `Bn254G1Affine` / `Bn254G2Affine`: `(x, y)` in Montgomery `Fp`/`Fp2`,
//     with `infinity != 0` denoting the identity element.
//   * `Bn254G1Projective` / `Bn254G2Projective`: Jacobian `(X, Y, Z)` where
//     `Z == 0` denotes the identity element.
//
// Thread-safety & memory hygiene:
//   * All entry points synchronize safely over an internal pooled workspace
//     (no global single-SRS `std::once_flag` caching).
//   * Call `bn254_cuda_release_workspace()` after aggregation completes to
//     return transient device VRAM promptly so outer and native provers do
//     not contend for 32 GiB VRAM when run sequentially.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BN254_FFI_ABI_VERSION 1u

typedef enum Bn254CudaStatus {
    BN254_CUDA_OK = 0,
    BN254_CUDA_ERR_INVALID_ARG = 1,
    BN254_CUDA_ERR_NULL_PTR = 2,
    BN254_CUDA_ERR_CUDA = 100,
    BN254_CUDA_ERR_OOM = 101,
    BN254_CUDA_ERR_INTERNAL = 200,
} Bn254CudaStatus;

typedef struct Bn254Fp {
    uint64_t limbs[4];
} Bn254Fp;

typedef struct Bn254Fr {
    uint64_t limbs[4];
} Bn254Fr;

typedef struct Bn254Fp2 {
    Bn254Fp c0;
    Bn254Fp c1;
} Bn254Fp2;

typedef struct Bn254Fp6 {
    Bn254Fp2 c0;
    Bn254Fp2 c1;
    Bn254Fp2 c2;
} Bn254Fp6;

typedef struct Bn254Fp12 {
    Bn254Fp6 c0;
    Bn254Fp6 c1;
} Bn254Fp12;

typedef struct Bn254G1Affine {
    Bn254Fp x;
    Bn254Fp y;
    uint32_t infinity;
    uint32_t _pad0;
} Bn254G1Affine;

typedef struct Bn254G1Projective {
    Bn254Fp x;
    Bn254Fp y;
    Bn254Fp z;
} Bn254G1Projective;

typedef struct Bn254G2Affine {
    Bn254Fp2 x;
    Bn254Fp2 y;
    uint32_t infinity;
    uint32_t _pad0;
} Bn254G2Affine;

typedef struct Bn254G2Projective {
    Bn254Fp2 x;
    Bn254Fp2 y;
    Bn254Fp2 z;
} Bn254G2Projective;

typedef struct Bn254MillerTermDesc {
    uint32_t g1_idx;
    uint32_t g2_idx;
} Bn254MillerTermDesc;

typedef struct Bn254MillerProductDesc {
    uint32_t term_offset;
    uint32_t term_count;
} Bn254MillerProductDesc;

uint32_t bn254_cuda_abi_version(void);

int32_t bn254_cuda_g1_msm(
    const Bn254G1Affine* bases,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G1Projective* out);

int32_t bn254_cuda_g1_msm_pair(
    const Bn254G1Affine* bases_a,
    const Bn254G1Affine* bases_b,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G1Projective* out_a,
    Bn254G1Projective* out_b);

int32_t bn254_cuda_g2_msm(
    const Bn254G2Affine* bases,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G2Projective* out);

int32_t bn254_cuda_g2_msm_pair(
    const Bn254G2Affine* bases_a,
    const Bn254G2Affine* bases_b,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G2Projective* out_a,
    Bn254G2Projective* out_b);

int32_t bn254_cuda_g1_scale_pair(
    const Bn254G1Affine* in_a,
    const Bn254G1Affine* in_b,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G1Affine* out_a,
    Bn254G1Affine* out_b);

int32_t bn254_cuda_g2_scale(
    const Bn254G2Affine* in,
    const Bn254Fr* scalars,
    uint64_t len,
    uint32_t scalars_are_mont,
    Bn254G2Affine* out);

// Batched GLV folding: out[v][i] = left[v][i] + [scalar] * right[v][i]
// for v in 0..num_vecs, i in 0..len.
int32_t bn254_cuda_g1_fold_batch(
    const Bn254G1Affine* const* lefts,
    const Bn254G1Affine* const* rights,
    uint32_t num_vecs,
    uint64_t len,
    const Bn254Fr* scalar,
    uint32_t scalar_is_mont,
    Bn254G1Affine* const* outs);

int32_t bn254_cuda_g2_fold_batch(
    const Bn254G2Affine* const* lefts,
    const Bn254G2Affine* const* rights,
    uint32_t num_vecs,
    uint64_t len,
    const Bn254Fr* scalar,
    uint32_t scalar_is_mont,
    Bn254G2Affine* const* outs);

// Batched multi-Miller loop matching `ark_bn254::Bn254::multi_miller_loop`
// (D-type sextic twist). Each unique G1 slice in `g1_vecs[0..num_g1_vecs]`
// and each G2 slice in `g2_vecs[0..num_g2_vecs]` has length `len`.
int32_t bn254_cuda_miller_products(
    const Bn254G1Affine* const* g1_vecs,
    uint32_t num_g1_vecs,
    const Bn254G2Affine* const* g2_vecs,
    uint32_t num_g2_vecs,
    uint64_t len,
    const Bn254MillerProductDesc* products,
    uint32_t num_products,
    const Bn254MillerTermDesc* terms,
    uint32_t total_terms,
    Bn254Fp12* out_products);

// Validates `len` Groth16 proofs `(a[i], b[i], c[i])` on GPU (canonical Fp,
// on-curve G1/G2, non-zero infinity consistency, and Dai et al. G2 subgroup).
// Writes the smallest invalid index into `*first_bad_idx`, or `len` if all pass.
int32_t bn254_cuda_validate_groth16_proofs(
    const Bn254G1Affine* a,
    const Bn254G2Affine* b,
    const Bn254G1Affine* c,
    uint64_t len,
    uint64_t* first_bad_idx);

void bn254_cuda_release_workspace(void);

#ifdef __cplusplus
}
#endif
