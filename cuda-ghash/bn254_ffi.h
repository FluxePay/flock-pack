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

// ---- GPU-Resident GIPA Prover Session --------------------------------------
// Keeps proof arrays (a, b, c) and SRS arrays (v1, v2, w1, w2) GPU-resident
// across Validation -> Pass 1 -> Scale -> Pass 2 -> GIPA rounds, overlapping
// G1/G2 and Miller/MSM work across 2 non-blocking CUDA streams.
typedef struct Bn254GipaSession Bn254GipaSession;

int32_t bn254_cuda_session_create(
    const Bn254G1Affine* a,
    const Bn254G2Affine* b,
    const Bn254G1Affine* c,
    const Bn254G2Affine* v1,
    const Bn254G2Affine* v2,
    const Bn254G1Affine* w1,
    const Bn254G1Affine* w2,
    uint64_t n,
    uint32_t validate_proofs,
    uint64_t* first_bad_idx,
    Bn254GipaSession** out_session);

int32_t bn254_cuda_session_pass1(
    Bn254GipaSession* session,
    Bn254Fp12 out_pass1[12]);

int32_t bn254_cuda_session_scale(
    Bn254GipaSession* session,
    const Bn254Fr* r_vec,
    const Bn254Fr* r_inv,
    uint32_t scalars_are_mont);

int32_t bn254_cuda_session_pass2(
    Bn254GipaSession* session,
    Bn254Fp12 out_miller[7],
    Bn254G1Projective* out_s_l,
    Bn254G1Projective* out_s_r);

int32_t bn254_cuda_session_fold(
    Bn254GipaSession* session,
    const Bn254Fr* c_scalar,
    const Bn254Fr* c_inv_scalar,
    uint32_t scalars_are_mont);

int32_t bn254_cuda_session_gipa_round(
    Bn254GipaSession* session,
    Bn254Fp12 out_miller[10],
    Bn254G1Projective* out_raw_l,
    Bn254G1Projective* out_raw_r);

int32_t bn254_cuda_session_download(
    Bn254GipaSession* session,
    Bn254G1Affine* out_a,
    Bn254G2Affine* out_b,
    Bn254G1Affine* out_c,
    Bn254G2Affine* out_v1,
    Bn254G2Affine* out_v2,
    Bn254G1Affine* out_w1,
    Bn254G1Affine* out_w2);

void bn254_cuda_session_destroy(Bn254GipaSession* session);

void bn254_cuda_release_workspace(void);

#ifdef __cplusplus
}
#endif
