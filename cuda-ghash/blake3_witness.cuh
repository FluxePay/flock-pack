// BLAKE3 R1CS witness generation on GPU — byte-exact port of
// src/r1cs_hashes/blake3.rs::build_block_witness_ab_packed_into driven by
// common.rs::drive_witness_packed_and_lincheck (the S4 "GPU witness" target).
//
// Layout: the **Option F** encoding (zk.golf BLAKE3 record) — each G is two
// fused 3-operand ADDs (61 product rows each: 31 majority + 30 ripple) plus
// two 2-operand ADDs (31 carry rows), 184 bits generically; round 1's four
// column G's read c = IV[g] (a compile-time constant), which trims their
// ADD_C1 group to 30/30/29/29 rows, so G bases are a prefix sum, not a
// uniform stride. The I/O regions are 128-bit aligned:
//   words 0-1  cv       [0, 256)     words 2-3  out_lo  [256, 512)
//   words 4-7  m        [512, 1024)  word  8    params  [1024, 1152)
//   words 9-10 out_hi   [1152, 1408) G blocks   [1408, 11706)
// and the constant pin sits at the very END (bit 11,706).
//
// Per BLAKE3 block (Compression = cv[8], m[16], counter, block_len, flags):
//   - run the 7-round / 8-G trace, materializing every product row,
//   - OR the bits into the block's K/64 = 256-u64 slices of z / a / b
//     (z = witness/products, a = A-side operands, b = B-side operands;
//      linear "= word" rows put `word` in z & a and all-ones in b),
//   - then a separate kernel bit-transposes each 8-block group into the
//     lincheck stripe (K bytes per group).
//
// Pure integer ops (u32/u64) — no field math, independent of f128.cuh.
// Host-compilable for oracle validation: the serial builder and layout
// helpers build under a plain C++ compiler (the kernels and the lane-parallel
// builder are guarded behind __CUDACC__).
#pragma once
#include <cstdint>

#ifndef __CUDACC__
#define B3_DEV inline
#define B3_CONST_QUAL static const
#else
#define B3_DEV __device__ __forceinline__
#define B3_CONST_QUAL static __device__ __constant__
#endif

typedef unsigned long long b3u64;

// ---- constants (verbatim from blake3.rs) ----------------------------------
#define B3_K_LOG 14
#define B3_K (1 << B3_K_LOG)            // 16384
#define B3_U64_PER_BLOCK (B3_K / 64)    // 256
#define B3_N_ROUNDS 7
#define B3_N_G_PER_ROUND 8
#define B3_N_G (B3_N_ROUNDS * B3_N_G_PER_ROUND) // 56
#define B3_WORD_BITS 32
#define B3_CARRY_BITS 31                // WORD_BITS - 1
#define B3_RIPPLE_BITS 30               // WORD_BITS - 2 (fused add layer 2)
#define B3_FADD_BITS 61                 // 31 majority + 30 ripple
#define B3_G_STRIDE 184                 // generic G: 2*61 + 2*31
#ifndef B3_TPB
#define B3_TPB 128
#endif

// layout bases (I/O-aligned Option F layout)
#define B3_CV_BASE 0
#define B3_OUT_LO_BASE 256
#define B3_M_BASE 512
#define B3_T_LO_BASE 1024
#define B3_T_HI_BASE 1056
#define B3_BLEN_BASE 1088
#define B3_FLAGS_BASE 1120
#define B3_OUT_HI_BASE 1152
#define B3_GS_BASE 1408
#define B3_Z_CONST_POS 11706            // = G_BASE[N_G]
#define B3_USEFUL_BITS 11707
#define B3_USEFUL_F128 ((B3_USEFUL_BITS + 127) / 128)  // 92 dense F128 cols per row
#define B3_F128_PER_BLOCK (B3_K / 128)                 // 128 max F128 cols per row

// within-G bit offsets (relative to the G base)
#define B3_OFF_MAJ1 0
#define B3_OFF_RIP1 31
#define B3_OFF_C1 61
#define B3_OFF_MAJ2G 92                 // generic G (c1 = 31 rows)
#define B3_OFF_RIP2G 123
#define B3_OFF_C2G 153

// Materialized rows of G g's ADD_C1 (c + d_1): round 1's column G's read
// c = IV[g] — IV[0]/IV[1] odd → 30 rows, IV[2]/IV[3] even with bit 1 set →
// 29; every other G pays the full 31 (blake3.rs::g_c1_rows).
B3_DEV int b3_g_c1_rows(int g) { return (g < 2) ? 30 : (g < 4) ? 29 : 31; }

// First bit of G g's block: prefix sum of 183/183/182/182 then 184 each
// (blake3.rs::G_BASE). Branch-arithmetic, no local array (see B3_PERM_R note).
B3_DEV int b3_g_base(int g) {
    return (g >= 4) ? (2138 + (g - 4) * B3_G_STRIDE)
                    : (B3_GS_BASE + g * 183 - (g >= 3 ? 1 : 0));
}

B3_CONST_QUAL uint32_t B3_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

B3_CONST_QUAL int B3_G_LANES[8][4] = {
    {0, 4, 8, 12}, {1, 5, 9, 13}, {2, 6, 10, 14}, {3, 7, 11, 15},
    {0, 5, 10, 15}, {1, 6, 11, 12}, {2, 7, 8, 13}, {3, 4, 9, 14}};

B3_CONST_QUAL int B3_G_MSG_IDX[8][2] = {
    {0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}, {12, 13}, {14, 15}};

// B3_MSG_PERM composed r times — the message schedule as used in round r.
// Precomposed so the trace builder needs no runtime perm[]/next[] arrays:
// `perm[B3_MSG_PERM[i]]` forced those (and the m[] they index) into LOCAL
// memory (ptxas: 128 B stack), and the resulting per-G local loads were 45 GB
// of L2 traffic per witness build — the kernel's measured bottleneck (L2 94%,
// DRAM 40%). PERM_R[0]=id, PERM_R[r][i]=PERM_R[r-1][MSG_PERM[i]]
// (= blake3.rs::per_round_msg_idx's composition).
B3_CONST_QUAL int B3_PERM_R[B3_N_ROUNDS][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

// ---- bit-packing primitives (verbatim from common.rs) ---------------------
B3_DEV void b3_or_bit_at(b3u64* buf, int bit) {
    buf[bit >> 6] |= 1ull << (bit & 63);
}
B3_DEV void b3_or_u32_at_bit(b3u64* buf, int bit, uint32_t val) {
    int idx = bit >> 6, s = bit & 63;
    buf[idx] |= (b3u64)val << s;
    if (s > 32) buf[idx + 1] |= (b3u64)val >> (64 - s);
}
B3_DEV uint32_t b3_rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

// add_carry_parts: sum, left=(x^cin)&0x7FFFFFFF, right=(y^cin)&…, carry=left&right.
B3_DEV uint32_t b3_add_carry(uint32_t x, uint32_t y,
                             uint32_t* left, uint32_t* right,
                             uint32_t* carry) {
    uint32_t sum = x + y;
    uint32_t cin = sum ^ x ^ y;
    uint32_t l = (x ^ cin) & 0x7FFFFFFFu;
    uint32_t r = (y ^ cin) & 0x7FFFFFFFu;
    *left = l; *right = r; *carry = l & r;
    return sum;
}

// fused_add3_parts (common.rs): x + y + m mod 2^32 as one carry-save layer +
// ripple — 61 product rows. Layer 1 (bits 0..30): majority products
// w_i = (x_i^m_i)(y_i^m_i). Layer 2 (bits 1..30, stored >>1): ripple products
// of p = x^y^m against bw = (w^m)<<1. out triples are [left, right, prod].
B3_DEV uint32_t b3_fused_add3(uint32_t x, uint32_t y, uint32_t m,
                              uint32_t maj[3], uint32_t rip[3]) {
    uint32_t xm = x ^ m, ym = y ^ m;
    uint32_t w = xm & ym;
    uint32_t p = x ^ y ^ m;
    uint32_t bw = (w ^ m) << 1;
    uint32_t sum = p + bw;
    uint32_t cin = sum ^ p ^ bw;
    uint32_t rl = p ^ cin, rr = bw ^ cin;
    maj[0] = xm & 0x7FFFFFFFu;
    maj[1] = ym & 0x7FFFFFFFu;
    maj[2] = w & 0x7FFFFFFFu;
    rip[0] = (rl >> 1) & 0x3FFFFFFFu;
    rip[1] = (rr >> 1) & 0x3FFFFFFFu;
    rip[2] = ((rl & rr) >> 1) & 0x3FFFFFFFu;
    return sum;
}

// BitRecord<3>: push a u32 at record-bit POS, flush ORs the 3-word record
// (one <=184-bit G block) into `buf` at bit `base` with spill into buf[bi+3].
B3_DEV void b3_rec_push(b3u64 rec[3], int pos, uint32_t val) {
    int idx = pos >> 6, s = pos & 63;
    rec[idx] |= (b3u64)val << s;
    if (s > 32) rec[idx + 1] |= (b3u64)val >> (64 - s);
}
B3_DEV void b3_rec_flush(const b3u64 rec[3], b3u64* buf, int base) {
    int bi = base >> 6, s = base & 63;
    b3u64 spill = 0;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        buf[bi + j] |= (rec[j] << s) | spill;
        spill = (rec[j] >> 1) >> (63 - s);  // = rec[j] >> (64 - s), no UB at s=0
    }
    buf[bi + 3] |= spill;
}

// ---- one G's trace record --------------------------------------------------
// Computes G `g` on state lanes (la,lb,lc,ld) with message words (mx,my),
// pushes the `which` slice's rows (0:z = products, 1:a = left operands,
// 2:b = right operands) into rec, and updates the state. The two fused ADDs
// push [left,right,prod] triples slice-selected; the two 2-op ADDs push
// (carry|left|right); round 1's column G's mask + shift ADD_C1 down to its
// trimmed width (blake3.rs's push3! runtime path).
#define B3_SEL3(t) ((which == 0) ? (t)[2] : (which == 1) ? (t)[0] : (t)[1])
#define B3_SELC ((which == 0) ? C : (which == 1) ? L : R)
B3_DEV void b3_g_update(b3u64 rec[3], int which, int g, uint32_t* st,
                        int la, int lb, int lc, int ld,
                        uint32_t mx, uint32_t my, uint32_t iv_g) {
    uint32_t a_val = st[la], b_val = st[lb], c_val = st[lc], d_val = st[ld];
    uint32_t maj[3], rip[3];
    uint32_t L, R, C;

    uint32_t a_1 = b3_fused_add3(a_val, b_val, mx, maj, rip);
    b3_rec_push(rec, B3_OFF_MAJ1, B3_SEL3(maj));
    b3_rec_push(rec, B3_OFF_RIP1, B3_SEL3(rip));
    uint32_t d_1 = b3_rotr(d_val ^ a_1, 16);

    uint32_t c_1;
    if (g < 4) {
        // c = IV[g] is constant: the low 1-2 carries are affine — shift the
        // trimmed group down to bit 0 of its narrower slot.
        c_1 = b3_add_carry(iv_g, d_1, &L, &R, &C);
        int n = b3_g_c1_rows(g), t = B3_CARRY_BITS - n;
        uint32_t mask = (1u << n) - 1;
        b3_rec_push(rec, B3_OFF_C1, (B3_SELC >> t) & mask);
    } else {
        c_1 = b3_add_carry(c_val, d_1, &L, &R, &C);
        b3_rec_push(rec, B3_OFF_C1, B3_SELC);
    }
    uint32_t b_1 = b3_rotr(b_val ^ c_1, 12);

    uint32_t a_2 = b3_fused_add3(a_1, b_1, my, maj, rip);
    uint32_t d_2 = b3_rotr(d_1 ^ a_2, 8);
    uint32_t c_2 = b3_add_carry(c_1, d_2, &L, &R, &C);
    int maj2 = (g < 4) ? (B3_OFF_C1 + b3_g_c1_rows(g)) : B3_OFF_MAJ2G;
    b3_rec_push(rec, maj2, B3_SEL3(maj));
    b3_rec_push(rec, maj2 + B3_CARRY_BITS, B3_SEL3(rip));
    b3_rec_push(rec, maj2 + B3_FADD_BITS, B3_SELC);
    uint32_t b_new = b3_rotr(b_1 ^ c_2, 7);

    st[la] = a_2; st[lb] = b_new; st[lc] = c_2; st[ld] = d_2;
}
#undef B3_SELC

// ---- per-block trace builder ----------------------------------------------
// Builds one `which` slice (0:z, 1:a, 2:b) of one block's trace into `buf`
// (256 u64, caller-zeroed; shared or local). Linear "= word" rows put `word`
// in z & a and all-ones in b → LINVAL; the constant pin (z[0]·z[0] = z[0])
// is a 1 in all three slices.
#define LINVAL(v) ((which == 2) ? 0xFFFFFFFFu : (uint32_t)(v))
B3_DEV void b3_build_trace(b3u64* buf, int which,
                           const uint32_t cv[8], const uint32_t m[16],
                           uint32_t counter_lo, uint32_t counter_hi,
                           uint32_t block_len, uint32_t flags) {
    b3_or_bit_at(buf, B3_Z_CONST_POS);  // constant pin: 1 in all three
#pragma unroll
    for (int w = 0; w < 8; w++) b3_or_u32_at_bit(buf, B3_CV_BASE + 32 * w, LINVAL(cv[w]));
#pragma unroll
    for (int i = 0; i < 16; i++) b3_or_u32_at_bit(buf, B3_M_BASE + 32 * i, LINVAL(m[i]));
    b3_or_u32_at_bit(buf, B3_T_LO_BASE, LINVAL(counter_lo));
    b3_or_u32_at_bit(buf, B3_T_HI_BASE, LINVAL(counter_hi));
    b3_or_u32_at_bit(buf, B3_BLEN_BASE, LINVAL(block_len));
    b3_or_u32_at_bit(buf, B3_FLAGS_BASE, LINVAL(flags));

    uint32_t state[16];
#pragma unroll
    for (int w = 0; w < 8; w++) state[w] = cv[w];
#pragma unroll
    for (int w = 0; w < 8; w++) state[8 + w] = B3_IV[w];
    state[12] = counter_lo; state[13] = counter_hi;
    state[14] = block_len;  state[15] = flags;

    for (int r = 0; r < B3_N_ROUNDS; r++) {
        for (int gi = 0; gi < B3_N_G_PER_ROUND; gi++) {
            int g = r * B3_N_G_PER_ROUND + gi;
            int la = B3_G_LANES[gi][0], lb = B3_G_LANES[gi][1];
            int lc = B3_G_LANES[gi][2], ld = B3_G_LANES[gi][3];
            uint32_t mx = m[B3_PERM_R[r][B3_G_MSG_IDX[gi][0]]];
            uint32_t my = m[B3_PERM_R[r][B3_G_MSG_IDX[gi][1]]];
            b3u64 rec[3] = {0, 0, 0};
            b3_g_update(rec, which, g, state, la, lb, lc, ld, mx, my,
                        B3_IV[g < 4 ? g : 0]);
            b3_rec_flush(rec, buf, b3_g_base(g));
        }
    }

    // finalization XOR rows
#pragma unroll
    for (int w = 0; w < 8; w++) {
        uint32_t lo = state[w] ^ state[w + 8];
        uint32_t hi = state[w + 8] ^ cv[w];
        b3_or_u32_at_bit(buf, B3_OUT_LO_BASE + 32 * w, LINVAL(lo));
        b3_or_u32_at_bit(buf, B3_OUT_HI_BASE + 32 * w, LINVAL(hi));
    }
}
#undef LINVAL

// 8x8 bit-matrix transpose of a u64 (byte r = row r, bit t = col t): output
// byte t bit r = input byte r bit t (Hacker's Delight). Matches the scalar
// bit_transpose_64bytes per byte-chunk.
B3_DEV b3u64 b3_transpose8(b3u64 x) {
    b3u64 t;
    t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAull; x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCull; x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ull; x ^= t ^ (t << 28);
    return x;
}

// ---- direct-to-dense column-major Option-F streaming builder ---------------
// Generates Option-F BLAKE3 `(z, a, b)` words directly into column-major dense
// `F128` buffers `dst[col * n_t + row]` (`col = 0..used_cols`, `used_cols = 92`
// for `11,707` useful bits, zeroing padding bits `11,707..11,775` in col 91),
// matching `blake3.rs::generate_zab_dense_into_indexed` bit-for-bit.
//
// Because Option-F G-blocks occupy strictly monotonic bit positions `[1408, 11706)`
// starting at exact F128 col 11, streaming each G's `(maj1, rip1, c1, maj2, rip2, c2)`
// groups through a 1-F128 register accumulator requires ZERO shared/local memory,
// runs all 7 rounds in scalar registers (0 local spills), and writes 100% coalesced
// 16-byte `F128` stores across every warp of 32 consecutive rows.
//
// Host-compilable (`B3_DEV`) so host C++ tests can verify bit-for-bit equality
// against the Rust oracle without a GPU.
template <typename WordT, bool WRITE_AB>
struct B3DensePacker {
    WordT* __restrict__ q_slot;
    WordT* __restrict__ a_slot;
    WordT* __restrict__ b_slot;
    b3u64 stride;
    b3u64 row;
    b3u64 z_lo, z_hi;
    b3u64 a_lo, a_hi;
    b3u64 b_lo, b_hi;
    uint32_t col;
    uint32_t bit_pos; // 0..127

    B3_DEV void init(WordT* q, WordT* a, WordT* b, b3u64 n_t, b3u64 r, uint32_t start_col) {
        q_slot = q;
        a_slot = a;
        b_slot = b;
        stride = n_t;
        row = r;
        z_lo = 0ull; z_hi = 0ull;
        a_lo = 0ull; a_hi = 0ull;
        b_lo = 0ull; b_hi = 0ull;
        col = start_col;
        bit_pos = 0u;
    }

    B3_DEV void store_word(uint32_t c, b3u64 zlo, b3u64 zhi,
                           b3u64 alo, b3u64 ahi, b3u64 blo, b3u64 bhi) const {
        const b3u64 idx = (b3u64)c * stride + row;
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

    // Store a 128-bit aligned linear ("= word") I/O column: z = a = (lo, hi), b = ~0.
    B3_DEV void store_lin_col(uint32_t c, b3u64 lo, b3u64 hi) const {
        store_word(c, lo, hi, lo, hi, ~0ull, ~0ull);
    }

    // Push `nbits` (1 <= nbits <= 32) low bits of (vz, va, vb) into the column stream.
    // Precondition: bits >= nbits of vz, va, vb are zero.
    B3_DEV void push(uint32_t vz, uint32_t va, uint32_t vb, uint32_t nbits) {
        if (bit_pos < 64u) {
            z_lo |= (b3u64)vz << bit_pos;
            if constexpr (WRITE_AB) {
                a_lo |= (b3u64)va << bit_pos;
                b_lo |= (b3u64)vb << bit_pos;
            }
            if (bit_pos + nbits > 64u) {
                const uint32_t rsh = 64u - bit_pos;
                z_hi |= (b3u64)vz >> rsh;
                if constexpr (WRITE_AB) {
                    a_hi |= (b3u64)va >> rsh;
                    b_hi |= (b3u64)vb >> rsh;
                }
            }
            bit_pos += nbits;
        } else {
            const uint32_t s = bit_pos - 64u;
            z_hi |= (b3u64)vz << s;
            if constexpr (WRITE_AB) {
                a_hi |= (b3u64)va << s;
                b_hi |= (b3u64)vb << s;
            }
            bit_pos += nbits;
            if (bit_pos >= 128u) {
                store_word(col, z_lo, z_hi, a_lo, a_hi, b_lo, b_hi);
                col += 1u;
                bit_pos -= 128u;
                if (bit_pos > 0u) {
                    const uint32_t rsh = nbits - bit_pos;
                    z_lo = (b3u64)vz >> rsh;
                    if constexpr (WRITE_AB) {
                        a_lo = (b3u64)va >> rsh;
                        b_lo = (b3u64)vb >> rsh;
                    }
                } else {
                    z_lo = 0ull;
                    if constexpr (WRITE_AB) {
                        a_lo = 0ull;
                        b_lo = 0ull;
                    }
                }
                z_hi = 0ull;
                if constexpr (WRITE_AB) {
                    a_hi = 0ull;
                    b_hi = 0ull;
                }
            }
        }
    }

    B3_DEV void flush_final() {
        if (bit_pos > 0u) {
            store_word(col, z_lo, z_hi, a_lo, a_hi, b_lo, b_hi);
            col += 1u;
            bit_pos = 0u;
            z_lo = 0ull; z_hi = 0ull;
            if constexpr (WRITE_AB) {
                a_lo = 0ull; a_hi = 0ull;
                b_lo = 0ull; b_hi = 0ull;
            }
        }
    }
};

template <typename WordT, bool WRITE_AB>
B3_DEV void b3_g_dense_step(B3DensePacker<WordT, WRITE_AB>& pk,
                            int g,
                            uint32_t& a_val, uint32_t& b_val,
                            uint32_t& c_val, uint32_t& d_val,
                            uint32_t mx, uint32_t my, uint32_t iv_g) {
    uint32_t maj[3], rip[3];
    uint32_t L, R, C;

    uint32_t a_1 = b3_fused_add3(a_val, b_val, mx, maj, rip);
    pk.push(maj[2], maj[0], maj[1], B3_CARRY_BITS);
    pk.push(rip[2], rip[0], rip[1], B3_RIPPLE_BITS);
    uint32_t d_1 = b3_rotr(d_val ^ a_1, 16);

    uint32_t c_1;
    if (g < 4) {
        c_1 = b3_add_carry(iv_g, d_1, &L, &R, &C);
        int n = b3_g_c1_rows(g), t = B3_CARRY_BITS - n;
        uint32_t mask = (1u << n) - 1u;
        pk.push((C >> t) & mask, (L >> t) & mask, (R >> t) & mask, (uint32_t)n);
    } else {
        c_1 = b3_add_carry(c_val, d_1, &L, &R, &C);
        pk.push(C, L, R, B3_CARRY_BITS);
    }
    uint32_t b_1 = b3_rotr(b_val ^ c_1, 12);

    uint32_t a_2 = b3_fused_add3(a_1, b_1, my, maj, rip);
    uint32_t d_2 = b3_rotr(d_1 ^ a_2, 8);
    uint32_t c_2 = b3_add_carry(c_1, d_2, &L, &R, &C);
    pk.push(maj[2], maj[0], maj[1], B3_CARRY_BITS);
    pk.push(rip[2], rip[0], rip[1], B3_RIPPLE_BITS);
    pk.push(C, L, R, B3_CARRY_BITS);
    uint32_t b_new = b3_rotr(b_1 ^ c_2, 7);

    a_val = a_2;
    b_val = b_new;
    c_val = c_2;
    d_val = d_2;
}

template <typename WordT, bool WRITE_AB>
B3_DEV void b3_pack_row_dense(const uint32_t* __restrict__ cv_in,
                              const uint32_t* __restrict__ m_in,
                              b3u64 counter,
                              uint32_t block_len,
                              uint32_t flags,
                              WordT* __restrict__ q_slot,
                              WordT* __restrict__ a_slot,
                              WordT* __restrict__ b_slot,
                              b3u64 n_t,
                              b3u64 row,
                              uint32_t used_cols) {
    uint32_t s0 = cv_in[0], s1 = cv_in[1], s2 = cv_in[2], s3 = cv_in[3];
    uint32_t s4 = cv_in[4], s5 = cv_in[5], s6 = cv_in[6], s7 = cv_in[7];
    uint32_t s8  = 0x6a09e667u, s9  = 0xbb67ae85u;
    uint32_t s10 = 0x3c6ef372u, s11 = 0xa54ff53au;
    uint32_t s12 = (uint32_t)counter;
    uint32_t s13 = (uint32_t)(counter >> 32);
    uint32_t s14 = block_len;
    uint32_t s15 = flags;

    uint32_t m0  = m_in[0],  m1  = m_in[1],  m2  = m_in[2],  m3  = m_in[3];
    uint32_t m4  = m_in[4],  m5  = m_in[5],  m6  = m_in[6],  m7  = m_in[7];
    uint32_t m8  = m_in[8],  m9  = m_in[9],  m10 = m_in[10], m11 = m_in[11];
    uint32_t m12 = m_in[12], m13 = m_in[13], m14 = m_in[14], m15 = m_in[15];

    B3DensePacker<WordT, WRITE_AB> pk;
    pk.init(q_slot, a_slot, b_slot, n_t, row, B3_GS_BASE / 128u); // col 11

    // Aligned I/O input words:
    //   cols 0..1: cv[0..8]
    //   cols 4..7: m[0..16]
    //   col  8:    counter_lo | counter_hi | block_len | flags
    pk.store_lin_col(0u, (b3u64)s0  | ((b3u64)s1  << 32), (b3u64)s2  | ((b3u64)s3  << 32));
    pk.store_lin_col(1u, (b3u64)s4  | ((b3u64)s5  << 32), (b3u64)s6  | ((b3u64)s7  << 32));
    pk.store_lin_col(4u, (b3u64)m0  | ((b3u64)m1  << 32), (b3u64)m2  | ((b3u64)m3  << 32));
    pk.store_lin_col(5u, (b3u64)m4  | ((b3u64)m5  << 32), (b3u64)m6  | ((b3u64)m7  << 32));
    pk.store_lin_col(6u, (b3u64)m8  | ((b3u64)m9  << 32), (b3u64)m10 | ((b3u64)m11 << 32));
    pk.store_lin_col(7u, (b3u64)m12 | ((b3u64)m13 << 32), (b3u64)m14 | ((b3u64)m15 << 32));
    pk.store_lin_col(8u, counter, (b3u64)block_len | ((b3u64)flags << 32));

    // 7 rounds stream bits [1408, 11706) across cols 11..91 (ends at col 91, bit 58).
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int r = 0; r < B3_N_ROUNDS; ++r) {
        const int g0 = r * B3_N_G_PER_ROUND;
        // 4 column G's
        b3_g_dense_step(pk, g0 + 0, s0, s4, s8,  s12, m0,  m1,  0x6a09e667u);
        b3_g_dense_step(pk, g0 + 1, s1, s5, s9,  s13, m2,  m3,  0xbb67ae85u);
        b3_g_dense_step(pk, g0 + 2, s2, s6, s10, s14, m4,  m5,  0x3c6ef372u);
        b3_g_dense_step(pk, g0 + 3, s3, s7, s11, s15, m6,  m7,  0xa54ff53au);
        // 4 diagonal G's
        b3_g_dense_step(pk, g0 + 4, s0, s5, s10, s15, m8,  m9,  0u);
        b3_g_dense_step(pk, g0 + 5, s1, s6, s11, s12, m10, m11, 0u);
        b3_g_dense_step(pk, g0 + 6, s2, s7, s8,  s13, m12, m13, 0u);
        b3_g_dense_step(pk, g0 + 7, s3, s4, s9,  s14, m14, m15, 0u);

        if (r < B3_N_ROUNDS - 1) {
            // In-register BLAKE3 message schedule permutation:
            // MSG_PERMUTATION = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
            uint32_t t0  = m2,  t1  = m6,  t2  = m3,  t3  = m10;
            uint32_t t4  = m7,  t5  = m0,  t6  = m4,  t7  = m13;
            uint32_t t8  = m1,  t9  = m11, t10 = m12, t11 = m5;
            uint32_t t12 = m9,  t13 = m14, t14 = m15, t15 = m8;
            m0 = t0;   m1 = t1;   m2 = t2;   m3 = t3;
            m4 = t4;   m5 = t5;   m6 = t6;   m7 = t7;
            m8 = t8;   m9 = t9;   m10 = t10; m11 = t11;
            m12 = t12; m13 = t13; m14 = t14; m15 = t15;
        }
    }

    // Constant pin at bit 11,706 (bit 58 of col 91): 1 in all three slices.
    // Padding bits 11,707..11,775 in col 91 are automatically 0.
    pk.push(1u, 1u, 1u, 1u);
    pk.flush_final(); // writes col 91, advances pk.col to 92

    for (uint32_t c = pk.col; c < used_cols; ++c) {
        pk.store_word(c, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull);
    }

    // Aligned I/O output words:
    //   cols 2..3:  out_lo[w] = state[w] ^ state[w + 8]
    //   cols 9..10: out_hi[w] = state[w + 8] ^ cv[w]
    uint32_t lo0 = s0 ^ s8,  lo1 = s1 ^ s9,  lo2 = s2 ^ s10, lo3 = s3 ^ s11;
    uint32_t lo4 = s4 ^ s12, lo5 = s5 ^ s13, lo6 = s6 ^ s14, lo7 = s7 ^ s15;
    pk.store_lin_col(2u, (b3u64)lo0 | ((b3u64)lo1 << 32), (b3u64)lo2 | ((b3u64)lo3 << 32));
    pk.store_lin_col(3u, (b3u64)lo4 | ((b3u64)lo5 << 32), (b3u64)lo6 | ((b3u64)lo7 << 32));

    uint32_t hi0 = s8  ^ cv_in[0], hi1 = s9  ^ cv_in[1], hi2 = s10 ^ cv_in[2], hi3 = s11 ^ cv_in[3];
    uint32_t hi4 = s12 ^ cv_in[4], hi5 = s13 ^ cv_in[5], hi6 = s14 ^ cv_in[6], hi7 = s15 ^ cv_in[7];
    pk.store_lin_col(9u,  (b3u64)hi0 | ((b3u64)hi1 << 32), (b3u64)hi2 | ((b3u64)hi3 << 32));
    pk.store_lin_col(10u, (b3u64)hi4 | ((b3u64)hi5 << 32), (b3u64)hi6 | ((b3u64)hi7 << 32));
}

#ifdef __CUDACC__

// ---- lane-parallel trace builder -------------------------------------------
// 12 lanes build one block's three slices concurrently: which = lane>>2 picks
// the slice (z/a/b), gsub = lane&3 picks one of the 4 independent G-functions
// per phase (BLAKE3 rounds = 4 column Gs then 4 diagonal Gs; each phase's Gs
// touch disjoint state quadruples, so they run in parallel with a warp sync
// between phases). Adjacent Gs' trace records share boundary words, so
// record flushes use shared-memory atomicOr; OR accumulation of disjoint bits
// commutes, so the result is bit-identical to the serial builder. `st` is the
// per-which shared state[16]; ALL 32 lanes must call (uniform __syncwarp),
// non-working lanes pass work=false.
__device__ __forceinline__ void b3_rec_flush_atomic(const b3u64 rec[3], b3u64* buf, int base) {
    int bi = base >> 6, s = base & 63;
    b3u64 spill = 0;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        atomicOr((unsigned long long*)&buf[bi + j], (rec[j] << s) | spill);
        spill = (rec[j] >> 1) >> (63 - s);
    }
    atomicOr((unsigned long long*)&buf[bi + 3], spill);
}
// `m` MUST point to shared (or otherwise cheaply dynamically-indexable) memory:
// the message schedule indexes it with runtime values from B3_PERM_R.
static __device__ void b3_build_trace_par(b3u64* buf, uint32_t* st, int which, int gsub, bool work,
                                   const uint32_t cv[8], const uint32_t* __restrict__ m,
                                   uint32_t counter_lo, uint32_t counter_hi,
                                   uint32_t block_len, uint32_t flags) {
#define LINVAL(v) ((which == 2) ? 0xFFFFFFFFu : (uint32_t)(v))
    if (work && gsub == 0) {
        b3_or_bit_at(buf, B3_Z_CONST_POS);
#pragma unroll
        for (int w = 0; w < 8; w++) b3_or_u32_at_bit(buf, B3_CV_BASE + 32 * w, LINVAL(cv[w]));
#pragma unroll
        for (int i = 0; i < 16; i++) b3_or_u32_at_bit(buf, B3_M_BASE + 32 * i, LINVAL(m[i]));
        b3_or_u32_at_bit(buf, B3_T_LO_BASE, LINVAL(counter_lo));
        b3_or_u32_at_bit(buf, B3_T_HI_BASE, LINVAL(counter_hi));
        b3_or_u32_at_bit(buf, B3_BLEN_BASE, LINVAL(block_len));
        b3_or_u32_at_bit(buf, B3_FLAGS_BASE, LINVAL(flags));
#pragma unroll
        for (int w = 0; w < 8; w++) { st[w] = cv[w]; st[8 + w] = B3_IV[w]; }
        st[12] = counter_lo; st[13] = counter_hi; st[14] = block_len; st[15] = flags;
    }
    __syncwarp();

    for (int r = 0; r < B3_N_ROUNDS; r++) {
        for (int phase = 0; phase < 2; phase++) {
            if (work) {
                int gi = phase * 4 + gsub;
                int g = r * B3_N_G_PER_ROUND + gi;
                int la = B3_G_LANES[gi][0], lb = B3_G_LANES[gi][1];
                int lc = B3_G_LANES[gi][2], ld = B3_G_LANES[gi][3];
                uint32_t mx = m[B3_PERM_R[r][B3_G_MSG_IDX[gi][0]]];
                uint32_t my = m[B3_PERM_R[r][B3_G_MSG_IDX[gi][1]]];
                b3u64 rec[3] = {0, 0, 0};
                b3_g_update(rec, which, g, st, la, lb, lc, ld, mx, my,
                            B3_IV[g < 4 ? g : 0]);
                b3_rec_flush_atomic(rec, buf, b3_g_base(g));
            }
            __syncwarp();
        }
    }

    if (work && gsub == 0) {
#pragma unroll
        for (int w = 0; w < 8; w++) {
            uint32_t lo = st[w] ^ st[w + 8];
            uint32_t hi = st[w + 8] ^ cv[w];
            b3_or_u32_at_bit(buf, B3_OUT_LO_BASE + 32 * w, LINVAL(lo));
            b3_or_u32_at_bit(buf, B3_OUT_HI_BASE + 32 * w, LINVAL(hi));
        }
    }
    __syncwarp();
#undef LINVAL
}

// ---- warp-per-block witness kernel -----------------------------------------
// One WARP per BLAKE3 block: 12 lanes build the three `which` slices into a
// SHARED 2 KB buffer (the old thread-per-block kernel built it in a per-thread
// LOCAL buffer — ~1.5 MB of hot state per SM, thrashing L1 and spilling ~9 GB
// to DRAM at m=33), then all 32 lanes copy it out warp-coalesced.
// Padding blocks (n_blocks <= blk < n_total) get the ZERO-input Compression
// trace — what the Rust generator emits for them (the const-wire pin).
#ifndef B3_WIT_WARPS
#define B3_WIT_WARPS 2
#endif
static __global__ void blake3_witness_blocks(const uint32_t* __restrict__ cv_all,
                                      const uint32_t* __restrict__ m_all,
                                      const b3u64* __restrict__ ctr_all,
                                      const uint32_t* __restrict__ blen_all,
                                      const uint32_t* __restrict__ flags_all,
                                      int n_blocks, long long n_total,
                                      b3u64* __restrict__ z, b3u64* __restrict__ a,
                                      b3u64* __restrict__ b) {
    __shared__ b3u64 sbuf[B3_WIT_WARPS][3][B3_U64_PER_BLOCK + 1];   // +1: bank stagger
    __shared__ uint32_t sstate[B3_WIT_WARPS][3][16];
    __shared__ uint32_t smsg[B3_WIT_WARPS][17];    // per-warp message words (+1 stagger)
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    long long blk = (long long)blockIdx.x * B3_WIT_WARPS + wid;
    if (blk >= n_total) return;                    // warp-uniform exit
    bool active = (blk < n_blocks);

    // 12 builder lanes: which = lane>>2 (slice), gsub = lane&3 (G within phase).
    bool work = lane < 12;
    int which_l = work ? (lane >> 2) : 0, gsub = lane & 3;
    uint32_t cv[8] = {0};
    b3u64 counter = 0; uint32_t block_len = 0, flags = 0;
    // Message words live in SHARED, one copy per warp: the schedule indexes them
    // with runtime values, and a per-lane register array would be demoted to
    // local memory (see B3_PERM_R comment — that cost 45 GB of L2 per build).
    if (lane < 16) smsg[wid][lane] = active ? m_all[blk * 16 + lane] : 0;
    if (active && work) {
#pragma unroll
        for (int w = 0; w < 8; w++) cv[w] = cv_all[blk * 8 + w];
        counter = ctr_all[blk];
        block_len = blen_all[blk];
        flags = flags_all[blk];
    }
    uint32_t counter_lo = (uint32_t)counter;
    uint32_t counter_hi = (uint32_t)(counter >> 32);

    for (int w2 = 0; w2 < 3; w2++)
        for (int j = lane; j < B3_U64_PER_BLOCK; j += 32) sbuf[wid][w2][j] = 0;
    __syncwarp();
    b3_build_trace_par(sbuf[wid][which_l], sstate[wid][which_l], which_l, gsub, work,
                       cv, smsg[wid], counter_lo, counter_hi, block_len, flags);
    b3u64* gout[3] = {z, a, b};
    for (int which = 0; which < 3; which++) {
        b3u64* gw = gout[which] + blk * B3_U64_PER_BLOCK;
#pragma unroll 4
        for (int j = lane; j < B3_U64_PER_BLOCK; j += 32) gw[j] = sbuf[wid][which][j];
    }
}

// ---- lincheck stripe transpose (port of transpose_8_u64s_to_64_bytes ->
// bit_transpose_64bytes). One thread per (group, word i): the 64-byte output
// row is 8 independent 8x8 bit-transposes (one per byte-chunk). ----
static __global__ void blake3_lincheck_transpose(const b3u64* __restrict__ z, long long n_total,
                                          uint8_t* __restrict__ z_lincheck) {
    long long total = (n_total / 8) * (long long)B3_U64_PER_BLOCK;
    long long stride = (long long)gridDim.x * blockDim.x;   // grid-stride: cappable grid
    for (long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x; tid < total; tid += stride) {
        long long g = tid / B3_U64_PER_BLOCK;
        int i = (int)(tid - g * B3_U64_PER_BLOCK);

        b3u64 lanes[8];
#pragma unroll
        for (int lane = 0; lane < 8; lane++)
            lanes[lane] = z[(8 * g + lane) * (long long)B3_U64_PER_BLOCK + i];

        b3u64* dst = (b3u64*)(z_lincheck + g * (long long)B3_K + (long long)i * 64);
#pragma unroll
        for (int b_chunk = 0; b_chunk < 8; b_chunk++) {
            // src byte r = byte b_chunk of lanes[r].
            b3u64 src = 0;
#pragma unroll
            for (int r = 0; r < 8; r++)
                src |= ((lanes[r] >> (8 * b_chunk)) & 0xFFull) << (8 * r);
            dst[b_chunk] = b3_transpose8(src);  // LE: byte t → out[b_chunk*8 + t]
        }
    }
}

// ---- host launchers -------------------------------------------------------

inline void launch_blake3_witness_blocks(const uint32_t* cv, const uint32_t* m,
                                         const b3u64* ctr, const uint32_t* blen,
                                         const uint32_t* flags, int n_blocks,
                                         long long n_total, b3u64* z, b3u64* a, b3u64* b) {
    long long blocks = (n_total + B3_WIT_WARPS - 1) / B3_WIT_WARPS;
    blake3_witness_blocks<<<(unsigned)blocks, 32 * B3_WIT_WARPS>>>(cv, m, ctr, blen, flags,
                                                                   n_blocks, n_total, z, a, b);
}

inline void launch_blake3_lincheck_transpose(const b3u64* z, long long n_total,
                                             uint8_t* z_lincheck,
                                             cudaStream_t stream = 0, long long max_blocks = 0) {
    long long total = (n_total / 8) * (long long)B3_U64_PER_BLOCK;
    long long blocks = (total + 255) / 256;
    if (max_blocks > 0 && blocks > max_blocks) blocks = max_blocks;   // thin co-run grid
    blake3_lincheck_transpose<<<(unsigned)blocks, 256, 0, stream>>>(z, n_total, z_lincheck);
}

// ---- direct-to-dense column-major GPU pack kernel (Win S4) -----------------
// One thread per BLAKE3 compression row; warps of 32 consecutive rows issue
// 100% coalesced 16-byte stores into `d_q_slot[col * n_t + row]` (and
// `d_a_slot`, `d_b_slot` when `WRITE_AB == true`).
template <typename InputT, typename WordT, bool WRITE_AB>
__global__ void __launch_bounds__(128, 4) blake3_gpu_pack_dense_kernel(
    const InputT* __restrict__ d_inputs,
    b3u64 n_t,
    uint32_t used_cols,
    WordT* __restrict__ d_q_slot,
    WordT* __restrict__ d_a_slot,
    WordT* __restrict__ d_b_slot)
{
    const b3u64 stride = (b3u64)gridDim.x * (b3u64)blockDim.x;
    for (b3u64 row = (b3u64)blockIdx.x * (b3u64)blockDim.x + (b3u64)threadIdx.x;
         row < n_t;
         row += stride) {
        const InputT* inp = d_inputs + row;
        b3_pack_row_dense<WordT, WRITE_AB>(
            inp->cv, inp->m, (b3u64)inp->counter, inp->block_len, inp->flags,
            d_q_slot, d_a_slot, d_b_slot, n_t, row, used_cols);
    }
}

template <typename InputT, typename WordT>
inline cudaError_t launch_blake3_gpu_pack_dense(
    const InputT* d_inputs,
    uint64_t n_t,
    uint32_t used_cols,
    WordT* d_q_slot,
    WordT* d_a_slot,
    WordT* d_b_slot,
    cudaStream_t stream = 0)
{
    static_assert(sizeof(InputT) == 112, "BLAKE3 input struct must be 112 bytes");
    static_assert(sizeof(WordT) == 16, "Dense witness word must be 16 bytes (F128)");
    if (n_t == 0ull || used_cols == 0u) return cudaSuccess;
    if (used_cols < B3_USEFUL_F128 || used_cols > B3_F128_PER_BLOCK) {
        return cudaErrorInvalidValue;
    }
    if (!d_inputs || !d_q_slot) return cudaErrorInvalidValue;
    const bool write_ab = (d_a_slot != nullptr && d_b_slot != nullptr);
    constexpr uint32_t TPB = 128u;
    const uint64_t raw_blocks = (n_t + TPB - 1ull) / TPB;
    const unsigned grid = (unsigned)(raw_blocks > 65535ull ? 65535ull : raw_blocks);
    if (write_ab) {
        blake3_gpu_pack_dense_kernel<InputT, WordT, true><<<grid, TPB, 0, stream>>>(
            d_inputs, (b3u64)n_t, used_cols, d_q_slot, d_a_slot, d_b_slot);
    } else {
        blake3_gpu_pack_dense_kernel<InputT, WordT, false><<<grid, TPB, 0, stream>>>(
            d_inputs, (b3u64)n_t, used_cols, d_q_slot, nullptr, nullptr);
    }
    return cudaGetLastError();
}

#endif  // __CUDACC__
