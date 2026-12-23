// Direct-to-dense GPU Keccak-f[1600] R1CS witness generator (`KeccakF1600Gpu`).
//
// 100% bit-exact match to `crates/flock-pq-agg/src/tables.rs::KeccakF1600Table::builder()`:
//   - `k_log = 16` (`65,536` bits), `useful_bits = 54,528` (`426` dense F128 columns).
//   - Every 64-bit Keccak lane lands on an exact 64-bit F128 half-word boundary:
//       cols   0..12: input lanes `st[0..24]` (`Gate::Input`: `z = a = b = st`)
//       col       12: `lo = st[24]` (`Gate::Input`), `hi = 0` (`Gate::Linear([])`: `z=a=0, b=~0`)
//       col       13: bit 0 = `const_pin` (`one`, `z=a=b=1`), bits 1..127 = `Gate::Linear([])`
//                     (`z = (1, 0)`, `a = (1, 0)`, `b = (~0, ~0)`)
//       24 rounds × 15 cols (`360` cols):
//         * `5` Theta column-parity `bc[0..5]` (`Gate::Linear`: `z = a = bc, b = ~0`)
//         * `25` Chi product `(~r1) & r2` (`Gate::Product`: `z = (~r1)&r2, a = ~r1, b = r2`)
//       3 deterministic state flushes after rounds `5, 11, 17` × 13 cols (`39` cols):
//         * `25` `st[0..25]` (`Gate::Linear`: `z = a = st, b = ~0`) + `64` zero `Linear` bits
//       cols 413..426 (`13` cols): final output state `st[0..25]` (`Gate::Linear`) + `64` zero bits
//
// 1 thread per row, 25 `uint64_t` lanes in registers, 0 shared memory, 0 bit shifts,
// 100% coalesced 16-byte `F128` stores across 32 consecutive rows.
// Host-compilable (`KEC_DEV`) for C++ bit-exact oracle validation without a GPU.
#pragma once
#include <cstdint>

#ifndef __CUDACC__
#define KEC_DEV inline
#define KEC_CONST_QUAL static const
#define KEC_UNROLL
#else
#define KEC_DEV __device__ __forceinline__
#define KEC_CONST_QUAL static __device__ __constant__
#define KEC_UNROLL _Pragma("unroll")
#endif

#define KEC_K_LOG 16u
#define KEC_OUT_WORD_START 413u
#define KEC_USEFUL_F128 426u
#define KEC_USEFUL_BITS (KEC_USEFUL_F128 * 128u) // 54,528
#define KEC_F128_PER_BLOCK (1u << (KEC_K_LOG - 7u)) // 512

KEC_CONST_QUAL uint64_t KEC_RNDC[24] = {
    0x0000000000000001ull, 0x0000000000008082ull,
    0x800000000000808aull, 0x8000000080008000ull,
    0x000000000000808bull, 0x0000000080000001ull,
    0x8000000080008081ull, 0x8000000000008009ull,
    0x000000000000008aull, 0x0000000000000088ull,
    0x0000000080008009ull, 0x000000008000000aull,
    0x000000008000808bull, 0x800000000000008bull,
    0x8000000000008089ull, 0x8000000000008003ull,
    0x8000000000008002ull, 0x8000000000000080ull,
    0x000000000000800aull, 0x800000008000000aull,
    0x8000000080008081ull, 0x8000000000008080ull,
    0x0000000080000001ull, 0x8000000080008008ull,
};

KEC_CONST_QUAL int KEC_ROTC[24] = {
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
    27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
};

KEC_CONST_QUAL int KEC_PILN[24] = {
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
    15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
};

KEC_DEV uint64_t kec_rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

template <typename WordT, bool WRITE_AB>
KEC_DEV void kec_store_word(
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot,
    uint64_t n_t,
    uint64_t row,
    uint32_t col,
    uint64_t zlo, uint64_t zhi,
    uint64_t alo, uint64_t ahi,
    uint64_t blo, uint64_t bhi)
{
    const uint64_t idx = (uint64_t)col * n_t + row;
    WordT wz;
    wz.lo = zlo;
    wz.hi = zhi;
    q_slot[idx] = wz;
    if constexpr (WRITE_AB) {
        WordT wa;
        wa.lo = alo;
        wa.hi = ahi;
        WordT wb;
        wb.lo = blo;
        wb.hi = bhi;
        a_slot[idx] = wa;
        b_slot[idx] = wb;
    }
}

template <typename WordT, bool WRITE_AB>
KEC_DEV void kec_pack_row_dense(
    const uint64_t* __restrict__ state_in,
    WordT* __restrict__ q_slot,
    WordT* __restrict__ a_slot,
    WordT* __restrict__ b_slot,
    uint64_t n_t,
    uint64_t row,
    uint32_t used_cols)
{
    uint64_t st[25];
KEC_UNROLL
    for (int i = 0; i < 25; ++i) {
        st[i] = state_in[i];
    }

    // Words 0..12: 24 input lanes (`Gate::Input`: z = a = b = st).
    uint32_t col = 0u;
KEC_UNROLL
    for (int w = 0; w < 12; ++w) {
        const uint64_t lo = st[2 * w];
        const uint64_t hi = st[2 * w + 1];
        kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, col++,
                                        lo, hi, lo, hi, lo, hi);
    }
    // Word 12: lo = st[24] (`Gate::Input`), hi = 0 (`Gate::Linear([])`: z=a=0, b=~0).
    kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, col++,
                                    st[24], 0ull, st[24], 0ull, st[24], ~0ull);
    // Word 13: bit 0 = `one` (`Gate::Input` = 1), bits 1..127 = `Gate::Linear([])`.
    kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, col++,
                                    1ull, 0ull, 1ull, 0ull, ~0ull, ~0ull);

#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int r = 0; r < 24; ++r) {
        // 1. Theta: column parities `bc[0..5]` emitted as `Gate::Linear`.
        uint64_t bc[5];
KEC_UNROLL
        for (int i = 0; i < 5; ++i) {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, col++,
                                        bc[0], bc[1], bc[0], bc[1], ~0ull, ~0ull);
        kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, col++,
                                        bc[2], bc[3], bc[2], bc[3], ~0ull, ~0ull);

KEC_UNROLL
        for (int i = 0; i < 5; ++i) {
            const uint64_t d = bc[(i + 4) % 5] ^ kec_rotl64(bc[(i + 1) % 5], 1);
            st[i]      ^= d;
            st[i + 5]  ^= d;
            st[i + 10] ^= d;
            st[i + 15] ^= d;
            st[i + 20] ^= d;
        }

        // 2. Rho + Pi
        uint64_t t = st[1];
KEC_UNROLL
        for (int step = 0; step < 24; ++step) {
            const int j = KEC_PILN[step];
            const uint64_t next = st[j];
            st[j] = kec_rotl64(t, KEC_ROTC[step]);
            t = next;
        }

        // 3. Chi: emit 25 `Gate::Product(~r1, r2)` lanes paired cleanly with `bc[4]`.
        //    First word pairs `(bc[4], chi[0])`; next 12 words pair `(chi[1..25])`.
        uint64_t pend_z = bc[4];
        uint64_t pend_a = bc[4];
        uint64_t pend_b = ~0ull;
        bool has_pend = true;

KEC_UNROLL
        for (int j = 0; j < 25; j += 5) {
            const uint64_t r0 = st[j + 0];
            const uint64_t r1 = st[j + 1];
            const uint64_t r2 = st[j + 2];
            const uint64_t r3 = st[j + 3];
            const uint64_t r4 = st[j + 4];
            const uint64_t row_v[5] = {r0, r1, r2, r3, r4};
KEC_UNROLL
            for (int i = 0; i < 5; ++i) {
                const uint64_t not_r1 = ~row_v[(i + 1) % 5];
                const uint64_t rv2    =  row_v[(i + 2) % 5];
                const uint64_t prod   = not_r1 & rv2;
                st[j + i] = row_v[i] ^ prod;
                if (has_pend) {
                    kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, col++,
                                                    pend_z, prod, pend_a, not_r1, pend_b, rv2);
                    has_pend = false;
                } else {
                    pend_z = prod;
                    pend_a = not_r1;
                    pend_b = rv2;
                    has_pend = true;
                }
            }
        }

        // 4. Iota
        st[0] ^= KEC_RNDC[r];

        // 5. Periodic deterministic state flush after rounds 5, 11, 17 (`13` words).
        if (r == 5 || r == 11 || r == 17) {
KEC_UNROLL
            for (int w = 0; w < 12; ++w) {
                const uint64_t lo = st[2 * w];
                const uint64_t hi = st[2 * w + 1];
                kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, col++,
                                                lo, hi, lo, hi, ~0ull, ~0ull);
            }
            kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, col++,
                                            st[24], 0ull, st[24], 0ull, ~0ull, ~0ull);
        }
    }

    // Output words `413..426` (`13` words: `25` `st` `Linear` u64s + 64 zero bits).
KEC_UNROLL
    for (int w = 0; w < 12; ++w) {
        const uint64_t lo = st[2 * w];
        const uint64_t hi = st[2 * w + 1];
        kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, col++,
                                        lo, hi, lo, hi, ~0ull, ~0ull);
    }
    kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, col++,
                                    st[24], 0ull, st[24], 0ull, ~0ull, ~0ull);

    for (uint32_t c = col; c < used_cols; ++c) {
        kec_store_word<WordT, WRITE_AB>(q_slot, a_slot, b_slot, n_t, row, c,
                                        0ull, 0ull, 0ull, 0ull, 0ull, 0ull);
    }
}

#ifdef __CUDACC__

#include "f128.cuh"
#include "union_ffi.h"

template <bool WRITE_AB>
__global__ void __launch_bounds__(128, 4) keccak_gpu_pack_dense_kernel(
    const FlockKeccakInput* __restrict__ d_in,
    uint64_t n_t,
    uint32_t used_cols,
    F128* __restrict__ d_q_slot,
    F128* __restrict__ d_a_slot,
    F128* __restrict__ d_b_slot)
{
    const uint64_t row = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (row >= n_t) return;
    kec_pack_row_dense<F128, WRITE_AB>(
        d_in[row].state, d_q_slot, d_a_slot, d_b_slot, n_t, row, used_cols);
}

inline cudaError_t launch_keccak_gpu_pack_dense(
    const FlockKeccakInput* d_in,
    uint64_t n_t,
    uint32_t used_cols,
    F128* d_q_slot,
    F128* d_a_slot,
    F128* d_b_slot,
    cudaStream_t stream)
{
    if (n_t == 0 || used_cols == 0) return cudaSuccess;
    const unsigned tpb = 128u;
    const unsigned grid = (unsigned)((n_t + tpb - 1ull) / tpb);
    if (d_a_slot && d_b_slot) {
        keccak_gpu_pack_dense_kernel<true><<<grid, tpb, 0, stream>>>(
            d_in, n_t, used_cols, d_q_slot, d_a_slot, d_b_slot);
    } else {
        keccak_gpu_pack_dense_kernel<false><<<grid, tpb, 0, stream>>>(
            d_in, n_t, used_cols, d_q_slot, nullptr, nullptr);
    }
    return cudaGetLastError();
}

#endif // __CUDACC__
