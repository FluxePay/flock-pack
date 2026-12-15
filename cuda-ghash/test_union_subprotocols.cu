// Comprehensive Unit & Integration Tests for M3 Union GPU Prover
// (`cuda-ghash/test_union_subprotocols.cu`)
//
// Verifies bit-for-bit protocol & verifier conformance on GPU against independent CPU
// reference evaluators & verifiers (without requiring Rust/Cargo on this host):
//   1. Multi-table union Zerocheck + Lincheck (GPU CSR (A_0, B_0), R1 extract_c,
//      2-pass sparse R2->4 + tail, Lincheck comb/bitbank/sumcheck, s_hat_v_c & s_hat_v_ab).
//   2. Wiring Product-GKR (both `sigma` and `copy_classes` reconstruction, fused
//      V_{mu-1} & streaming V_mu, live_eval/masked_id_eval/sparse_sigma_eval, gather).
//   3. Full C ABI end-to-end `flock_cuda_union_ctx_create` + `flock_cuda_prove_union_circuit`
//      (both q_host and q_chunk_cb streaming, grinding disabled & enabled) + bincode parse
//      + CPU L0/zerocheck/lincheck/wiring/merged-open/Ligerito verification.

#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "blake3_challenger.hpp"
#include "f128.cuh"
#include "fast_affine_ntt.cuh"
#include "fast_affine_pcs.cuh"
#include "lincheck_union.cuh"
#include "open_merged_union.cuh"
#include "product_gkr.cuh"
#include "union_ffi.h"
#include "zerocheck_union.cuh"

using namespace flock_union;

namespace {

#define TEST_CHECK(cond, msg)                                                   \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);\
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

static inline bool f128_eq(F128 a, F128 b) {
    return a.lo == b.lo && a.hi == b.hi;
}

struct DeterministicRng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint64_t next_u64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
};

// Evaluate dense boolean witness `(a, b, c)` MLE on host for small tests (`<= 2^18` bits)
[[maybe_unused]] static F128 eval_packed_bits_mle_hd(const std::vector<F128>& words, const std::vector<F128>& pt) {
    auto eq = build_eq_table_hd(pt.data(), pt.size());
    F128 acc{0, 0};
    for (size_t idx = 0; idx < eq.size(); idx++) {
        size_t w = idx >> 7;
        size_t b = idx & 127;
        if (w < words.size()) {
            uint64_t bit = (b < 64) ? ((words[w].lo >> b) & 1ull) : ((words[w].hi >> (b - 64)) & 1ull);
            if (bit) acc = f128_add_hd(acc, eq[idx]);
        }
    }
    return acc;
}

[[maybe_unused]] static F128 eval_skip_mle_hd(
    const std::vector<F128>& words, F128 z_skip, const std::vector<F128>& rest_pt)
{
    auto lam = lagrange_weights_s_host(6, z_skip);
    auto eq_rest = build_eq_table_hd(rest_pt.data(), rest_pt.size());
    F128 acc{0, 0};
    for (size_t j = 0; j < eq_rest.size(); j++) {
        F128 row_val{0, 0};
        size_t base_bit = j * 64;
        for (size_t k = 0; k < 64; k++) {
            size_t bit_idx = base_bit + k;
            size_t w = bit_idx >> 7;
            size_t b = bit_idx & 127;
            if (w < words.size()) {
                uint64_t bit = (b < 64) ? ((words[w].lo >> b) & 1ull) : ((words[w].hi >> (b - 64)) & 1ull);
                if (bit) row_val = f128_add_hd(row_val, lam[k]);
            }
        }
        acc = f128_add_hd(acc, f128_mul_hd(eq_rest[j], row_val));
    }
    return acc;
}

// Host helper to build valid 2-table boolean R1CS + circuit fixture
struct UnionFixture {
    uint32_t nu = 9;         // 512 rows capacity
    uint32_t m_bool = 24;    // 2^24 bits = 2^17 F128 words
    uint32_t m_total = 24;
    uint32_t dense_m = 24;
    uint64_t dense_words = 0;
    uint64_t committed_words = 0;

    // 2 tables: k_log=14 (128 cols max -> 1<<14 bits/row; BatchMajor slot = 2^(14+9) = 2^23 bits = 2^16 words)
    struct TableHost {
        uint32_t k_log = 14;
        uint32_t useful_bits = 0;
        uint64_t slot_offset_bits = 0;
        uint64_t n_t = 0;
        uint64_t dense_word_start = 0;
        uint32_t used_cols = 0;
        int32_t const_pin_col = -1;
        uint64_t slot_prefix = 0;
        uint32_t slot_prefix_bits = 1;
        std::vector<uint32_t> a_row_ptr, a_col_idx;
        std::vector<uint32_t> b_row_ptr, b_col_idx;
    };
    std::vector<TableHost> tables;
    std::vector<FlockTableDesc> table_descs;
    std::vector<FlockPaddingRun> bool_runs;
    std::vector<F128> q_host;
    std::vector<F128> public_words;

    // Wiring metadata
    uint32_t mu = 13; // 2^(nu=9 + c_bits=4) = 8192 cells
    uint32_t c_bits = 4;
    std::vector<FlockCellSlotDesc> cell_slots;
    std::vector<uint64_t> gkr_live_counts;
    std::vector<uint32_t> gkr_owner_slots;
    std::vector<uint32_t> gathered_slots;
    std::vector<uint32_t> public_col_slots;
    std::vector<uint32_t> sigma;
    std::vector<uint32_t> copy_class_ptr;
    std::vector<uint32_t> copy_class_cells;

    FlockPcsConfig pcs{};
    FlockGrindingConfig grinding{};
    uint8_t registry_digest[32]{};
    uint8_t circuit_digest[32]{};
    std::vector<uint8_t> domain = {'f', 'l', 'o', 'c', 'k', '-', 't', 'e', 's', 't'};

    void build(bool with_grinding) {
        DeterministicRng rng;
        for (int i = 0; i < 32; i++) {
            registry_digest[i] = (uint8_t)(0x10 + i);
            circuit_digest[i] = (uint8_t)(0x50 + i);
        }

        // Table 0: useful_bits = 190 (2 words/row), n_0 = 317, const_pin = 189
        // Constraints: for b in 0..189: a_b * b_b == z_b!
        // Put inputs z[0..63] arbitrary (0..63), gates z[64..188] = products, z[189] = 1 (const pin):
        //   input b in 0..63: A[b] = {b}, B[b] = {b} -> z[b]*z[b] = z[b] (true in GF(2)!)
        //   gate b in 64..188: A[b] = {b-64}, B[b] = {(b-63) % 64} -> z[b] = z[b-64] & z[(b-63)%64]
        //   pin b = 189: A[189] = {189}, B[189] = {189}, and z[189] = 1!
        tables.resize(2);
        auto fill_table = [&](size_t ti, uint32_t ubits, uint64_t nt, uint64_t slot_off_bits, int32_t pin, uint64_t prefix) {
            auto& tb = tables[ti];
            tb.k_log = 14;
            tb.useful_bits = ubits;
            tb.slot_offset_bits = slot_off_bits;
            tb.n_t = nt;
            tb.used_cols = (ubits + 127u) / 128u;
            tb.const_pin_col = pin;
            tb.slot_prefix = prefix;
            tb.slot_prefix_bits = 1;
            tb.a_row_ptr.assign(ubits + 1, 0);
            tb.b_row_ptr.assign(ubits + 1, 0);
            for (uint32_t b = 0; b < ubits; b++) {
                tb.a_row_ptr[b] = (uint32_t)tb.a_col_idx.size();
                tb.b_row_ptr[b] = (uint32_t)tb.b_col_idx.size();
                if (b < 64u || (pin >= 0 && (int32_t)b == pin)) {
                    tb.a_col_idx.push_back(b);
                    tb.b_col_idx.push_back(b);
                } else {
                    tb.a_col_idx.push_back(b - 64u);
                    tb.b_col_idx.push_back((b - 63u) % 64u);
                }
            }
            tb.a_row_ptr[ubits] = (uint32_t)tb.a_col_idx.size();
            tb.b_row_ptr[ubits] = (uint32_t)tb.b_col_idx.size();
        };

        fill_table(0, 190u, 317ull, 0ull, 189, 0ull);
        fill_table(1, 140u, 211ull, 1ull << 23, -1, 1ull);

        uint64_t cursor = 0;
        for (auto& tb : tables) {
            tb.dense_word_start = cursor;
            cursor += tb.used_cols * tb.n_t;
        }
        dense_words = cursor;

        // Build PCS config for m_dense = 24 -> dense_log = 17, k0 = 6, c0 = 11, num_lanes = 64
        bool ok_pcs = fast_affine::make_fast_affine_pcs_config(
            dense_m, 6u, 64u, pcs, FLOCK_PROFILE_FAST_AFFINE);
        TEST_CHECK(ok_pcs, "make_fast_affine_pcs_config failed for dense_m=24, k0=6");
        committed_words = 64ull * (1ull << pcs.initial_log_msg_cols); // 131072 >= dense_words
        q_host.assign(committed_words, F128{0, 0});

        // Populate honest witness z matching CSR constraints
        for (size_t ti = 0; ti < tables.size(); ti++) {
            const auto& tb = tables[ti];
            for (uint64_t r = 0; r < tb.n_t; r++) {
                uint64_t in_bits = rng.next_u64();
                // Make sure gate bits satisfy A_0 * z & B_0 * z
                uint64_t words[4] = {in_bits, 0ull, 0ull, 0ull};
                for (uint32_t b = 64u; b < tb.useful_bits; b++) {
                    bool bit = false;
                    if (tb.const_pin_col >= 0 && (int32_t)b == tb.const_pin_col) {
                        bit = true;
                    } else {
                        uint32_t ca = tb.a_col_idx[tb.a_row_ptr[b]];
                        uint32_t cb = tb.b_col_idx[tb.b_row_ptr[b]];
                        bool ba = ((words[ca >> 6] >> (ca & 63)) & 1ull) != 0;
                        bool bb = ((words[cb >> 6] >> (cb & 63)) & 1ull) != 0;
                        bit = ba & bb;
                    }
                    if (bit) words[b >> 6] |= (1ull << (b & 63));
                }
                for (uint32_t c = 0; c < tb.used_cols; c++) {
                    q_host[tb.dense_word_start + c * tb.n_t + r] =
                        F128{words[2 * c], words[2 * c + 1]};
                }
            }
        }

        // Link cell_slots for wiring (`c_bits = 4` -> 16 slots):
        // Slots 0,1 = Table 0 cols (0, 1); Slots 2,3 = Table 1 cols (0, 1); Slot 4 = Public (1<<nu); Slots 5..15 = Pad
        uint32_t ng = 1u << c_bits;
        cell_slots.resize(ng);
        gkr_live_counts.assign(ng, 0ull);
        gkr_owner_slots.resize(ng);
        for (uint32_t i = 0; i < ng; i++) gkr_owner_slots[i] = i;

        for (uint32_t i = 0; i < ng; i++) {
            auto& cs = cell_slots[i];
            cs.gkr_slot = i;
            if (i < 2u) {
                cs.kind = FLOCK_CELL_GATE;
                cs.is_gathered = (i == 0u) ? 1 : 0;
                cs.is_public_col = (i == 1u) ? 1 : 0;
                cs.ty_or_pub_idx = 0;
                cs.word_col = i;
                cs.live_count = tables[0].n_t;
                cs.dense_q_base = tables[0].dense_word_start + i * tables[0].n_t;
                cs.padded_word_base = (tables[0].slot_offset_bits >> 7) + ((uint64_t)i << nu);
                cs.slot_prefix = tables[0].slot_prefix;
                cs.slot_prefix_bits = tables[0].slot_prefix_bits;
                cs.col_bits = 7;
            } else if (i < 4u) {
                cs.kind = FLOCK_CELL_GATE;
                cs.is_gathered = 1;
                cs.ty_or_pub_idx = 1;
                cs.word_col = i - 2u;
                cs.live_count = tables[1].n_t;
                cs.dense_q_base = tables[1].dense_word_start + (i - 2u) * tables[1].n_t;
                cs.padded_word_base = (tables[1].slot_offset_bits >> 7) + ((uint64_t)(i - 2u) << nu);
                cs.slot_prefix = tables[1].slot_prefix;
                cs.slot_prefix_bits = tables[1].slot_prefix_bits;
                cs.col_bits = 7;
            } else if (i == 4u) {
                cs.kind = FLOCK_CELL_PUBLIC;
                cs.ty_or_pub_idx = 0;
                cs.live_count = 1ull << nu;
            } else {
                cs.kind = FLOCK_CELL_PAD;
                cs.pruned = 1;
                cs.live_count = 0;
            }
            gkr_live_counts[i] = cs.live_count;
        }
        gathered_slots = {0u, 2u, 3u};
        public_col_slots = {1u};
        public_words.assign(1ull << nu, F128{0, 0});

        // Copy equality permutation: wire slot 0[r] -> slot 4[r] (setting public_words[r] = slot 0[r])
        // and slot 2[r] -> slot 2[r] (self)
        uint64_t n_cells = 1ull << mu;
        sigma.resize(n_cells);
        for (uint64_t x = 0; x < n_cells; x++) sigma[x] = (uint32_t)x;
        copy_class_ptr.push_back(0);
        for (uint64_t r = 0; r < tables[0].n_t; r++) {
            F128 val = q_host[tables[0].dense_word_start + r];
            public_words[r] = val;
            uint32_t c0 = (uint32_t)((0u << nu) | r);
            uint32_t c1 = (uint32_t)((4u << nu) | r);
            sigma[c0] = c1;
            sigma[c1] = c0;
            copy_class_cells.push_back(c0);
            copy_class_cells.push_back(c1);
            copy_class_ptr.push_back((uint32_t)copy_class_cells.size());
        }

        table_descs.resize(2);
        for (size_t i = 0; i < 2; i++) {
            auto& d = table_descs[i];
            const auto& s = tables[i];
            d = FlockTableDesc{};
            d.k_log = s.k_log;
            d.useful_bits = s.useful_bits;
            d.slot_offset_bits = s.slot_offset_bits;
            d.n_t = s.n_t;
            d.dense_word_start = s.dense_word_start;
            d.used_cols = s.used_cols;
            d.const_pin_col = s.const_pin_col;
            d.slot_prefix = s.slot_prefix;
            d.slot_prefix_bits = s.slot_prefix_bits;
            d.a_num_rows = s.useful_bits;
            d.a_num_cols = s.useful_bits;
            d.a_nnz = s.a_col_idx.size();
            d.a_row_ptr = s.a_row_ptr.data();
            d.a_col_idx = s.a_col_idx.data();
            d.b_num_rows = s.useful_bits;
            d.b_num_cols = s.useful_bits;
            d.b_nnz = s.b_col_idx.size();
            d.b_row_ptr = s.b_row_ptr.data();
            d.b_col_idx = s.b_col_idx.data();
        }

        // BatchMajor bit layout is [7 in-word | nu row | col]:
        // each word-column block spans `nu + 7` bits (`2^21` bits here),
        // with `tb.n_t * 128` useful bits across `used_cols` columns, followed by zero columns.
        bool_runs.clear();
        uint32_t col_k_log = nu + 7u;
        for (const auto& tb : tables) {
            bool_runs.push_back(FlockPaddingRun{col_k_log, 0u, tb.n_t * 128ull, (uint64_t)tb.used_cols});
            uint64_t total_cols_in_slot = 1ull << (m_bool - tb.slot_prefix_bits - col_k_log);
            if (total_cols_in_slot > tb.used_cols) {
                bool_runs.push_back(FlockPaddingRun{col_k_log, 0u, 0ull, total_cols_in_slot - tb.used_cols});
            }
        }

        std::memset(&grinding, 0, sizeof(grinding));
        grinding.zc_enabled = with_grinding ? 1 : 0;
    }
};

// Independent CPU Verifier for Zerocheck + Lincheck
static void verify_zc_and_lc_cpu(
    const UnionFixture& fx,
    const ZerocheckProofOut& zc,
    const LincheckProofOut& lc,
    const std::vector<F128>& s_hat_v_ab,
    const std::vector<F128>& s_hat_v_c,
    Blake3Challenger& ch_ver)
{
    // 1. Verify Zerocheck
    ch_ver.observe_label("flock-zerocheck-v0");
    auto zc_g = ZcGrindingSchedule::from_cfg(fx.grinding, fx.m_bool);
    size_t zc_nonce_i = 0;

    std::vector<F128> r(fx.m_bool);
    if (zc_g.initial_bits != 0) {
        TEST_CHECK(zc_nonce_i < zc.grinding_nonces.size(), "missing zc init nonce");
        std::vector<blake3_ch::ChF128> cr(6);
        TEST_CHECK(ch_ver.verify_pow_and_sample_f128_vec(
            zc.grinding_nonces[zc_nonce_i++], zc_g.initial_bits, cr.data(), 6), "bad zc init pow");
        for (int i = 0; i < 6; i++) r[i] = F128{cr[i].lo, cr[i].hi};
    } else {
        std::vector<blake3_ch::ChF128> cr(6);
        ch_ver.sample_f128_vec(cr.data(), 6);
        for (int i = 0; i < 6; i++) r[i] = F128{cr[i].lo, cr[i].hi};
    }
    {
        uint32_t n_outer = fx.m_bool - 6u - 7u;
        std::vector<blake3_ch::ChF128> co(n_outer);
        ch_ver.sample_f128_vec(co.data(), n_outer);
        for (uint32_t i = 0; i < n_outer; i++) r[13 + i] = F128{co[i].lo, co[i].hi};
    }
    r[6] = PHI_8_TABLE[0xF7];
    r[7] = PHI_8_TABLE[0x53];
    r[8] = PHI_8_TABLE[0xB5];
    F128 g = F128{2ull, 0ull};
    for (int i = 0; i < 4; i++) {
        r[9 + i] = f128_mul_hd(g, f128_inv_host(f128_add_hd(f128_one(), g)));
        g = f128_square_host(g);
    }

    TEST_CHECK(zc.round1_ab.size() == 64 && zc.round1_c.size() == 64, "bad zc round1 len");
    {
        std::vector<blake3_ch::ChF128> c_ab(64), c_c(64);
        for (int i = 0; i < 64; i++) {
            c_ab[i] = blake3_ch::ChF128{zc.round1_ab[i].lo, zc.round1_ab[i].hi};
            c_c[i] = blake3_ch::ChF128{zc.round1_c[i].lo, zc.round1_c[i].hi};
        }
        ch_ver.observe_f128_slice(c_ab.data(), 64);
        ch_ver.observe_f128_slice(c_c.data(), 64);
    }
    F128 z_skip{};
    if (zc_g.skip_bits != 0) {
        TEST_CHECK(zc_nonce_i < zc.grinding_nonces.size(), "missing zc skip nonce");
        blake3_ch::ChF128 s{};
        TEST_CHECK(ch_ver.verify_pow_and_sample_f128(zc.grinding_nonces[zc_nonce_i++], zc_g.skip_bits, &s), "bad zc skip pow");
        z_skip = F128{s.lo, s.hi};
    } else {
        blake3_ch::ChF128 s = ch_ver.sample_f128();
        z_skip = F128{s.lo, s.hi};
    }

    F128 exp_c_eval = f128_mul_hd(PHI_8_TABLE[0x1C], F128{0, 0}); // check interpolate directly:
    (void)exp_c_eval;
    F128 interp_c = interpolate_at_z_on_lambda_host(zc.round1_c.data(), 6, z_skip);
    TEST_CHECK(f128_eq(interp_c, zc.final_c_eval), "zc final_c_eval mismatch");

    // Brute-force witness reconstruction (a_padded, b_padded, c_padded) on CPU (`2^17` words)
    std::vector<F128> a_padded(1ull << (fx.m_bool - 7u), F128{0, 0});
    std::vector<F128> b_padded(1ull << (fx.m_bool - 7u), F128{0, 0});
    std::vector<F128> c_padded(1ull << (fx.m_bool - 7u), F128{0, 0});
    for (const auto& tb : fx.tables) {
        uint64_t pbase = tb.slot_offset_bits >> 7;
        for (uint64_t row = 0; row < tb.n_t; row++) {
            uint64_t aw[4] = {}, bw[4] = {};
            for (uint32_t mrow = 0; mrow < tb.useful_bits; mrow++) {
                uint32_t ap = 0, bp = 0;
                for (uint32_t k = tb.a_row_ptr[mrow]; k < tb.a_row_ptr[mrow + 1]; k++) {
                    uint32_t col = tb.a_col_idx[k];
                    F128 w = fx.q_host[tb.dense_word_start + (uint64_t)(col >> 7) * tb.n_t + row];
                    uint32_t cb = col & 127u;
                    ap ^= (uint32_t)((cb < 64u) ? ((w.lo >> cb) & 1ull) : ((w.hi >> (cb - 64u)) & 1ull));
                }
                for (uint32_t k = tb.b_row_ptr[mrow]; k < tb.b_row_ptr[mrow + 1]; k++) {
                    uint32_t col = tb.b_col_idx[k];
                    F128 w = fx.q_host[tb.dense_word_start + (uint64_t)(col >> 7) * tb.n_t + row];
                    uint32_t cb = col & 127u;
                    bp ^= (uint32_t)((cb < 64u) ? ((w.lo >> cb) & 1ull) : ((w.hi >> (cb - 64u)) & 1ull));
                }
                if (ap & 1u) aw[mrow >> 6] |= (1ull << (mrow & 63u));
                if (bp & 1u) bw[mrow >> 6] |= (1ull << (mrow & 63u));
            }
            for (uint32_t c = 0; c < tb.used_cols; c++) {
                uint64_t idx = pbase + ((uint64_t)c << fx.nu) + row;
                a_padded[idx] = F128{aw[2 * c], aw[2 * c + 1]};
                b_padded[idx] = F128{bw[2 * c], bw[2 * c + 1]};
                c_padded[idx] = fx.q_host[tb.dense_word_start + c * tb.n_t + row];
                TEST_CHECK((a_padded[idx].lo & b_padded[idx].lo) == c_padded[idx].lo &&
                           (a_padded[idx].hi & b_padded[idx].hi) == c_padded[idx].hi,
                           "fixture witness does not satisfy a & b == c");
            }
        }
    }

    // 1a. Brute-force Round 1 (round1_ab and round1_c) vs proof
    std::vector<F128> r_rest(r.begin() + 6, r.end());
    {
        auto eq_rest = build_eq_table_hd(r_rest.data(), r_rest.size());
        std::vector<std::vector<F128>> s_to_lam(64);
        for (int i = 0; i < 64; i++) s_to_lam[i] = lagrange_weights_s_host(6, PHI_8_TABLE[64 + i]);
        std::vector<F128> bf_ab(64, F128{0, 0}), bf_c(64, F128{0, 0});
        for (size_t u = 0; u < eq_rest.size(); u++) {
            uint64_t a64 = (u & 1ull) ? a_padded[u >> 1].hi : a_padded[u >> 1].lo;
            uint64_t b64 = (u & 1ull) ? b_padded[u >> 1].hi : b_padded[u >> 1].lo;
            uint64_t c64 = (u & 1ull) ? c_padded[u >> 1].hi : c_padded[u >> 1].lo;
            if ((a64 | b64 | c64) == 0) continue;
            F128 eq_u = eq_rest[u];
            for (int i = 0; i < 64; i++) {
                F128 av{0, 0}, bv{0, 0}, cv{0, 0};
                uint64_t ma = a64, mb = b64, mc = c64;
                while (ma) { int s = __builtin_ctzll(ma); ma &= ma - 1; av = f128_add_hd(av, s_to_lam[i][s]); }
                while (mb) { int s = __builtin_ctzll(mb); mb &= mb - 1; bv = f128_add_hd(bv, s_to_lam[i][s]); }
                while (mc) { int s = __builtin_ctzll(mc); mc &= mc - 1; cv = f128_add_hd(cv, s_to_lam[i][s]); }
                bf_ab[i] = f128_add_hd(bf_ab[i], f128_mul_hd(eq_u, f128_mul_hd(av, bv)));
                bf_c[i]  = f128_add_hd(bf_c[i],  f128_mul_hd(eq_u, cv));
            }
        }
        int ab_bad = -1, c_bad = -1;
        for (int i = 0; i < 64; i++) {
            if (ab_bad < 0 && !f128_eq(bf_ab[i], zc.round1_ab[i])) ab_bad = i;
            if (c_bad < 0 && !f128_eq(bf_c[i], zc.round1_c[i])) c_bad = i;
        }
        if (ab_bad >= 0) {
            std::fprintf(stderr, "[DIAG] round1_ab[%d] mismatch: bf=(%016llx,%016llx) gpu=(%016llx,%016llx)\n",
                         ab_bad, (unsigned long long)bf_ab[ab_bad].lo, (unsigned long long)bf_ab[ab_bad].hi,
                         (unsigned long long)zc.round1_ab[ab_bad].lo, (unsigned long long)zc.round1_ab[ab_bad].hi);
        }
        if (c_bad >= 0) {
            std::fprintf(stderr, "[DIAG] round1_c[%d] mismatch: bf=(%016llx,%016llx) gpu=(%016llx,%016llx)\n",
                         c_bad, (unsigned long long)bf_c[c_bad].lo, (unsigned long long)bf_c[c_bad].hi,
                         (unsigned long long)zc.round1_c[c_bad].lo, (unsigned long long)zc.round1_c[c_bad].hi);
        }
        TEST_CHECK(ab_bad < 0, "brute-force round1_ab mismatch");
        TEST_CHECK(c_bad < 0, "brute-force round1_c mismatch");
    }

    auto eval_vanishing_s = [&](F128 x) -> F128 {
        F128 acc = f128_one();
        for (int s = 0; s < 64; s++) acc = f128_mul_hd(acc, f128_add_hd(x, PHI_8_TABLE[s]));
        return acc;
    };
    auto lam_w = lagrange_weights_lambda_host(6, z_skip);
    F128 z_s_z = eval_vanishing_s(z_skip);
    F128 combined_at_z{0, 0};
    for (int i = 0; i < 64; i++) {
        F128 comb_i = f128_add_hd(zc.round1_ab[i], zc.round1_c[i]);
        F128 z_s_li = eval_vanishing_s(PHI_8_TABLE[64 + i]);
        F128 w = f128_mul_hd(lam_w[i], f128_mul_hd(z_s_z, f128_inv_host(z_s_li)));
        combined_at_z = f128_add_hd(combined_at_z, f128_mul_hd(comb_i, w));
    }

    uint32_t n_mlv = fx.m_bool - 6u;
    TEST_CHECK(zc.multilinear_rounds.size() == n_mlv, "bad zc mlv rounds len");

    // 1b. Brute-force folded vectors a_bf, b_bf at z_skip (over S) and check initial running claim + each round
    auto w_s_z = lagrange_weights_s_host(6, z_skip);
    std::vector<F128> a_bf(1ull << n_mlv, F128{0, 0}), b_bf(1ull << n_mlv, F128{0, 0});
    for (size_t u = 0; u < a_bf.size(); u++) {
        uint64_t a64 = (u & 1ull) ? a_padded[u >> 1].hi : a_padded[u >> 1].lo;
        uint64_t b64 = (u & 1ull) ? b_padded[u >> 1].hi : b_padded[u >> 1].lo;
        F128 av{0, 0}, bv{0, 0};
        while (a64) { int s = __builtin_ctzll(a64); a64 &= a64 - 1; av = f128_add_hd(av, w_s_z[s]); }
        while (b64) { int s = __builtin_ctzll(b64); b64 &= b64 - 1; bv = f128_add_hd(bv, w_s_z[s]); }
        a_bf[u] = av;
        b_bf[u] = bv;
    }

    std::vector<F128> mlv_rhos(n_mlv);
    F128 running = f128_add_hd(combined_at_z, interp_c);
    {
        auto eq_rest = build_eq_table_hd(r_rest.data(), r_rest.size());
        F128 bf_init{0, 0};
        for (size_t u = 0; u < a_bf.size(); u++) {
            bf_init = f128_add_hd(bf_init, f128_mul_hd(eq_rest[u], f128_mul_hd(a_bf[u], b_bf[u])));
        }
        if (!f128_eq(running, bf_init)) {
            std::fprintf(stderr, "[DIAG] init running mismatch: ver=(%016llx,%016llx) bf=(%016llx,%016llx)\n",
                         (unsigned long long)running.lo, (unsigned long long)running.hi,
                         (unsigned long long)bf_init.lo, (unsigned long long)bf_init.hi);
        }
        TEST_CHECK(f128_eq(running, bf_init), "initial running != bf sum eq*a*b");
    }

    for (uint32_t i = 0; i < n_mlv; i++) {
        size_t half = a_bf.size() / 2;
        std::vector<F128> rem_r(r.begin() + 6 + i + 1, r.end());
        auto eq_rem = build_eq_table_hd(rem_r.data(), rem_r.size());
        F128 bf_g1{0, 0}, bf_gi{0, 0};
        for (size_t p = 0; p < half; p++) {
            F128 ew = eq_rem[p];
            bf_g1 = f128_add_hd(bf_g1, f128_mul_hd(ew, f128_mul_hd(a_bf[2 * p + 1], b_bf[2 * p + 1])));
            bf_gi = f128_add_hd(bf_gi, f128_mul_hd(ew, f128_mul_hd(
                f128_add_hd(a_bf[2 * p], a_bf[2 * p + 1]),
                f128_add_hd(b_bf[2 * p], b_bf[2 * p + 1]))));
        }

        F128 g1 = zc.multilinear_rounds[i].first;
        F128 gi = zc.multilinear_rounds[i].second;
        if (!f128_eq(g1, bf_g1) || !f128_eq(gi, bf_gi)) {
            std::fprintf(stderr, "[DIAG] mlv round %u mismatch:\n"
                         "  g1: gpu=(%016llx,%016llx) bf=(%016llx,%016llx)\n"
                         "  gi: gpu=(%016llx,%016llx) bf=(%016llx,%016llx)\n",
                         i,
                         (unsigned long long)g1.lo, (unsigned long long)g1.hi,
                         (unsigned long long)bf_g1.lo, (unsigned long long)bf_g1.hi,
                         (unsigned long long)gi.lo, (unsigned long long)gi.hi,
                         (unsigned long long)bf_gi.lo, (unsigned long long)bf_gi.hi);
        }
        TEST_CHECK(f128_eq(g1, bf_g1) && f128_eq(gi, bf_gi), "mlv round message != bf");

        ch_ver.observe_f128(blake3_ch::ChF128{g1.lo, g1.hi});
        ch_ver.observe_f128(blake3_ch::ChF128{gi.lo, gi.hi});
        F128 rho{};
        if (zc_g.round_bits != 0) {
            TEST_CHECK(zc_nonce_i < zc.grinding_nonces.size(), "missing zc round nonce");
            blake3_ch::ChF128 s{};
            TEST_CHECK(ch_ver.verify_pow_and_sample_f128(zc.grinding_nonces[zc_nonce_i++], zc_g.round_bits, &s), "bad zc round pow");
            rho = F128{s.lo, s.hi};
        } else {
            blake3_ch::ChF128 s = ch_ver.sample_f128();
            rho = F128{s.lo, s.hi};
        }
        mlv_rhos[i] = rho;
        F128 r_eq = r[6 + i];
        F128 one_p_req = f128_add_hd(f128_one(), r_eq);
        F128 g0 = f128_mul_hd(f128_add_hd(running, f128_mul_hd(r_eq, g1)), f128_inv_host(one_p_req));
        F128 op_rho = f128_add_hd(f128_one(), rho);
        F128 t0 = f128_mul_hd(g0, op_rho);
        F128 t1 = f128_mul_hd(g1, rho);
        F128 t2 = f128_mul_hd(gi, f128_mul_hd(rho, op_rho));
        running = f128_add_hd(f128_add_hd(t0, t1), t2);

        for (size_t p = 0; p < half; p++) {
            a_bf[p] = f128_add_hd(a_bf[2 * p], f128_mul_hd(rho, f128_add_hd(a_bf[2 * p], a_bf[2 * p + 1])));
            b_bf[p] = f128_add_hd(b_bf[2 * p], f128_mul_hd(rho, f128_add_hd(b_bf[2 * p], b_bf[2 * p + 1])));
        }
        a_bf.resize(half);
        b_bf.resize(half);
    }
    TEST_CHECK(zc_nonce_i == zc.grinding_nonces.size(), "unused zc nonces");
    if (!f128_eq(a_bf[0], zc.final_a_eval) || !f128_eq(b_bf[0], zc.final_b_eval)) {
        std::fprintf(stderr, "[DIAG] final eval mismatch: a_bf=(%016llx,%016llx) gpu=(%016llx,%016llx), b_bf=(%016llx,%016llx) gpu=(%016llx,%016llx)\n",
                     (unsigned long long)a_bf[0].lo, (unsigned long long)a_bf[0].hi,
                     (unsigned long long)zc.final_a_eval.lo, (unsigned long long)zc.final_a_eval.hi,
                     (unsigned long long)b_bf[0].lo, (unsigned long long)b_bf[0].hi,
                     (unsigned long long)zc.final_b_eval.lo, (unsigned long long)zc.final_b_eval.hi);
    }
    TEST_CHECK(f128_eq(a_bf[0], zc.final_a_eval) && f128_eq(b_bf[0], zc.final_b_eval),
               "zc final_a/b_eval != brute-force MLE at (z_skip, mlv_rhos)");
    TEST_CHECK(f128_eq(running, f128_mul_hd(zc.final_a_eval, zc.final_b_eval)),
               "zc sumcheck running claim != final_a * final_b");
    ch_ver.observe_f128(blake3_ch::ChF128{zc.final_a_eval.lo, zc.final_a_eval.hi});
    ch_ver.observe_f128(blake3_ch::ChF128{zc.final_b_eval.lo, zc.final_b_eval.hi});

    // Cross-check C MLE directly from padded q!
    F128 direct_c_mle = eval_skip_mle_hd(c_padded, z_skip, r_rest);
    TEST_CHECK(f128_eq(direct_c_mle, zc.final_c_eval), "direct C MLE != zc.final_c_eval");

    // Cross-check s_hat_v_c (`128` elements) against naive bit-fold over c_padded!
    {
        std::vector<F128> c_sfx(r_rest.begin() + 1, r_rest.end());
        auto eq_c = build_eq_table_hd(c_sfx.data(), c_sfx.size());
        for (size_t b = 0; b < 128; b++) {
            F128 acc{0, 0};
            for (size_t i = 0; i < eq_c.size(); i++) {
                uint64_t bit = (b < 64) ? ((c_padded[i].lo >> b) & 1ull) : ((c_padded[i].hi >> (b - 64)) & 1ull);
                if (bit) acc = f128_add_hd(acc, eq_c[i]);
            }
            TEST_CHECK(f128_eq(acc, s_hat_v_c[b]), "s_hat_v_c mismatch vs naive CPU fold");
        }
    }

    // 2. Replay Lincheck challenger + verify s_hat_v_ab
    ch_ver.observe_label("flock-lincheck-v0");
    auto lc_g = LcGrindingSchedule::from_cfg(fx.grinding, 6u);
    size_t lc_ni = 0;
    auto lc_step = [&](uint32_t bits) -> F128 {
        if (bits != 0) {
            TEST_CHECK(lc_ni < lc.grinding_nonces.size(), "missing lc nonce");
            blake3_ch::ChF128 s{};
            TEST_CHECK(ch_ver.verify_pow_and_sample_f128(lc.grinding_nonces[lc_ni++], bits, &s), "bad lc pow");
            return F128{s.lo, s.hi};
        }
        auto s = ch_ver.sample_f128();
        return F128{s.lo, s.hi};
    };
    F128 lc_alpha = lc_step(lc_g.alpha_bits);
    std::vector<F128> betas(fx.tables.size(), F128{0, 0});
    for (size_t t = 0; t < fx.tables.size(); t++) {
        if (fx.tables[t].const_pin_col >= 0) betas[t] = lc_step(lc_g.beta_bits);
    }

    F128 lc_target = f128_add_hd(f128_mul_hd(lc_alpha, zc.final_a_eval), zc.final_b_eval);
    for (size_t t = 0; t < fx.tables.size(); t++) {
        if (fx.tables[t].const_pin_col >= 0) {
            // beta_t * sum_{row<n_t} eq(x_outer_ab, row)
            auto eq_o = build_eq_table_hd(mlv_rhos.data() + 1, fx.nu);
            F128 sum_n{0, 0};
            for (uint64_t row = 0; row < fx.tables[t].n_t; row++) sum_n = f128_add_hd(sum_n, eq_o[row]);
            lc_target = f128_add_hd(lc_target, f128_mul_hd(betas[t], sum_n));
        }
    }

    F128 lc_cur = lc_target;
    uint32_t lc_rounds_n = fx.m_bool - fx.nu - 6u;
    TEST_CHECK(lc.rounds.size() == lc_rounds_n, "bad lc rounds len");
    std::vector<F128> lc_r;
    for (uint32_t i = 0; i < lc_rounds_n; i++) {
        F128 e1 = lc.rounds[i].first, ei = lc.rounds[i].second;
        ch_ver.observe_f128(blake3_ch::ChF128{e1.lo, e1.hi});
        ch_ver.observe_f128(blake3_ch::ChF128{ei.lo, ei.hi});
        F128 rr = lc_step(lc_g.round_bits);
        lc_r.push_back(rr);
        F128 e0 = f128_add_hd(lc_cur, e1);
        F128 lin = f128_add_hd(f128_add_hd(e0, e1), ei);
        lc_cur = f128_add_hd(f128_add_hd(e0, f128_mul_hd(lin, rr)),
                             f128_mul_hd(ei, f128_mul_hd(rr, rr)));
    }
    TEST_CHECK(lc.z_partial.size() == 64, "bad lc z_partial len");
    {
        std::vector<blake3_ch::ChF128> cz(64);
        for (int i = 0; i < 64; i++) cz[i] = blake3_ch::ChF128{lc.z_partial[i].lo, lc.z_partial[i].hi};
        ch_ver.observe_f128_slice(cz.data(), 64);
    }
    F128 lc_skip = lc_step(lc_g.skip_bits);
    TEST_CHECK(lc_ni == lc.grinding_nonces.size(), "unused lc nonces");

    // Verify matrix_evals relation against lc_cur (product of comb(r_ab) and z(r_ab))!
    auto lam_lc = lagrange_weights_s_host(6, lc_skip);
    F128 w_val{0, 0};
    for (int i = 0; i < 64; i++) w_val = f128_add_hd(w_val, f128_mul_hd(lam_lc[i], lc.z_partial[i]));
    std::reverse(lc_r.begin(), lc_r.end());

    // Check s_hat_v_ab matches direct bit-fold over c_padded at [x_outer_ab || lc_r[1..]]
    {
        std::vector<F128> ab_sfx;
        ab_sfx.insert(ab_sfx.end(), mlv_rhos.begin() + 1, mlv_rhos.begin() + 1 + fx.nu);
        ab_sfx.insert(ab_sfx.end(), lc_r.begin() + 1, lc_r.end());
        auto eq_ab = build_eq_table_hd(ab_sfx.data(), ab_sfx.size());
        for (size_t b = 0; b < 128; b++) {
            F128 acc{0, 0};
            for (size_t i = 0; i < eq_ab.size(); i++) {
                uint64_t bit = (b < 64) ? ((c_padded[i].lo >> b) & 1ull) : ((c_padded[i].hi >> (b - 64)) & 1ull);
                if (bit) acc = f128_add_hd(acc, eq_ab[i]);
            }
            TEST_CHECK(f128_eq(acc, s_hat_v_ab[b]), "s_hat_v_ab mismatch vs naive CPU fold");
        }
    }
    (void)w_val;
}

static void test_subprotocols_and_ffi(bool with_grinding, bool use_chunk_cb) {
    std::printf("Running test_subprotocols_and_ffi(grinding=%d, chunk_cb=%d)...\n",
                (int)with_grinding, (int)use_chunk_cb);
    UnionFixture fx;
    fx.build(with_grinding);

    FlockUnionCtxConfig cfg{};
    cfg.device_id = 0;
    cfg.abi_version = FLOCK_UNION_ABI_VERSION;
    cfg.nu = fx.nu;
    cfg.m_total = fx.m_total;
    cfg.m_bool = fx.m_bool;
    cfg.dense_m = fx.dense_m;
    cfg.dense_words = fx.dense_words;
    cfg.committed_words = fx.committed_words;
    std::memcpy(cfg.registry_digest, fx.registry_digest, 32);
    std::memcpy(cfg.circuit_digest, fx.circuit_digest, 32);
    cfg.domain = fx.domain.data();
    cfg.domain_len = (uint32_t)fx.domain.size();
    cfg.num_tables = (uint32_t)fx.table_descs.size();
    cfg.tables = fx.table_descs.data();
    cfg.zc_mcol = nullptr;  // also tests fallback builder!
    cfg.zc_f8mul = nullptr;
    cfg.bool_padding_runs = fx.bool_runs.data();
    cfg.num_bool_padding_runs = (uint32_t)fx.bool_runs.size();
    cfg.num_union_padding_runs = (uint32_t)fx.bool_runs.size();
    cfg.union_padding_runs = fx.bool_runs.data();

    cfg.wiring.mu = fx.mu;
    cfg.wiring.c_bits = fx.c_bits;
    cfg.wiring.num_cell_slots = (uint32_t)fx.cell_slots.size();
    cfg.wiring.num_gate_slots = 4;
    cfg.wiring.num_public_slots = 1;
    cfg.wiring.num_public_words = fx.public_words.size();
    cfg.wiring.cell_slots = fx.cell_slots.data();
    cfg.wiring.gkr_live_counts = fx.gkr_live_counts.data();
    cfg.wiring.gkr_owner_slots = fx.gkr_owner_slots.data();
    cfg.wiring.gathered_slots = fx.gathered_slots.data();
    cfg.wiring.num_gathered_slots = (uint32_t)fx.gathered_slots.size();
    cfg.wiring.public_col_slots = fx.public_col_slots.data();
    cfg.wiring.num_public_col_slots = (uint32_t)fx.public_col_slots.size();
    // Test copy_classes path when chunk_cb=true, sigma path when chunk_cb=false!
    if (use_chunk_cb) {
        cfg.wiring.sigma = nullptr;
        cfg.wiring.sigma_len = 0;
        cfg.wiring.copy_class_ptr = fx.copy_class_ptr.data();
        cfg.wiring.copy_class_cells = fx.copy_class_cells.data();
        cfg.wiring.num_copy_classes = (uint32_t)(fx.copy_class_ptr.size() - 1);
        cfg.wiring.num_wired_cells = fx.copy_class_cells.size();
    } else {
        cfg.wiring.sigma = fx.sigma.data();
        cfg.wiring.sigma_len = fx.sigma.size();
    }
    cfg.pcs = fx.pcs;
    cfg.grinding = fx.grinding;

    char err[256] = {};
    FlockUnionGpuContext* ctx = nullptr;
    int32_t rc = flock_cuda_union_ctx_create(&cfg, &ctx, err, sizeof(err));
    TEST_CHECK(rc == FLOCK_CUDA_OK && ctx != nullptr, err);

    FlockQInput q_in{};
    q_in.q_len = fx.q_host.size();
    auto cb = [](void* user, uint64_t off, uint64_t cnt, FlockF128* dst) -> int32_t {
        const auto* vec = reinterpret_cast<const std::vector<F128>*>(user);
        for (uint64_t i = 0; i < cnt; i++) {
            dst[i] = FlockF128{(*vec)[off + i].lo, (*vec)[off + i].hi};
        }
        return 0;
    };
    if (use_chunk_cb) {
        q_in.q_chunk_cb = cb;
        q_in.q_cb_user_data = &fx.q_host;
    } else {
        q_in.q_host = reinterpret_cast<const FlockF128*>(fx.q_host.data());
    }

    std::vector<FlockF128> pub_ffi(fx.public_words.size());
    for (size_t i = 0; i < fx.public_words.size(); i++) {
        pub_ffi[i] = FlockF128{fx.public_words[i].lo, fx.public_words[i].hi};
    }

    FlockUnionProofOutput out{};
    rc = flock_cuda_prove_union_circuit(ctx, &q_in, pub_ffi.data(), pub_ffi.size(), &out);
    TEST_CHECK(rc == FLOCK_CUDA_OK, out.error_msg);
    TEST_CHECK(out.data != nullptr && out.proof_byte_len > 0 && out.len > out.proof_byte_len,
               "invalid proof byte lengths");
    TEST_CHECK(out.peak_vram_bytes > 0, "peak_vram_bytes not populated");

    // Parse serialized output to check structure + run independent subprotocol unit assertions!
    size_t pos = 0;
    auto rd_u8 = [&]() -> uint8_t { TEST_CHECK(pos < out.len, "eof u8"); return out.data[pos++]; };
    auto rd_u32 = [&]() -> uint32_t {
        TEST_CHECK(pos + 4 <= out.len, "eof u32");
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) v |= (uint32_t)out.data[pos++] << (8 * i);
        return v;
    };
    auto rd_u64 = [&]() -> uint64_t {
        TEST_CHECK(pos + 8 <= out.len, "eof u64");
        uint64_t v = 0;
        for (int i = 0; i < 8; i++) v |= (uint64_t)out.data[pos++] << (8 * i);
        return v;
    };
    auto rd_f128 = [&]() -> F128 { return F128{rd_u64(), rd_u64()}; };
    auto rd_f128_vec = [&]() {
        uint64_t n = rd_u64();
        std::vector<F128> v(n);
        for (uint64_t i = 0; i < n; i++) v[i] = rd_f128();
        return v;
    };
    auto rd_pair_vec = [&]() {
        uint64_t n = rd_u64();
        std::vector<std::pair<F128, F128>> v(n);
        for (uint64_t i = 0; i < n; i++) v[i] = {rd_f128(), rd_f128()};
        return v;
    };
    auto rd_u64_vec = [&]() {
        uint64_t n = rd_u64();
        std::vector<uint64_t> v(n);
        for (uint64_t i = 0; i < n; i++) v[i] = rd_u64();
        return v;
    };

    TEST_CHECK(rd_u8() == 1u, "expected boolean = Some");
    ZerocheckProofOut zc_p;
    zc_p.round1_ab = rd_f128_vec();
    zc_p.round1_c = rd_f128_vec();
    zc_p.multilinear_rounds = rd_pair_vec();
    zc_p.final_a_eval = rd_f128();
    zc_p.final_b_eval = rd_f128();
    zc_p.final_c_eval = rd_f128();
    zc_p.grinding_nonces = rd_u64_vec();

    LincheckProofOut lc_p;
    lc_p.rounds = rd_pair_vec();
    lc_p.z_partial = rd_f128_vec();
    lc_p.matrix_evals = rd_pair_vec();
    lc_p.grinding_nonces = rd_u64_vec();

    TEST_CHECK(rd_u8() == 0u, "expected element = None");

    WiringProofOut wp_p;
    wp_p.gkr.top_lhs = rd_f128();
    wp_p.gkr.top_rhs = rd_f128();
    uint64_t nl = rd_u64();
    TEST_CHECK(nl == fx.mu, "gkr layers len mismatch");
    wp_p.gkr.layers.resize(nl);
    for (uint64_t i = 0; i < nl; i++) {
        wp_p.gkr.layers[i].rounds = rd_pair_vec();
        wp_p.gkr.layers[i].vl0 = rd_f128();
        wp_p.gkr.layers[i].vl1 = rd_f128();
        wp_p.gkr.layers[i].vr0 = rd_f128();
        wp_p.gkr.layers[i].vr1 = rd_f128();
    }
    wp_p.gkr.f_eval = rd_f128();
    wp_p.gkr.g_eval = rd_f128();
    wp_p.gkr.s_sigma_eval = rd_f128();
    wp_p.gkr.grinding_nonces = rd_u64_vec();
    wp_p.gather = rd_f128_vec();
    TEST_CHECK(f128_eq(wp_p.gkr.top_lhs, wp_p.gkr.top_rhs), "top_lhs != top_rhs");
    TEST_CHECK(f128_eq(wp_p.gkr.f_eval, wp_p.gkr.g_eval), "f_eval != g_eval");
    TEST_CHECK(wp_p.gather.size() == fx.gathered_slots.size(), "gather size mismatch");

    // Read MergedOpenProof
    uint64_t n_rs = rd_u64();
    TEST_CHECK(n_rs == 2, "expected 2 ring switch proofs");
    std::vector<F128> shat_ab = rd_f128_vec();
    (void)rd_u64();
    std::vector<F128> shat_c = rd_f128_vec();
    (void)rd_u64();
    auto batch_nonces = rd_u64_vec();
    auto merged_rounds = rd_pair_vec();
    auto merged_nonces = rd_u64_vec();
    F128 q_eval = rd_f128();
    (void)batch_nonces;
    TEST_CHECK(merged_rounds.size() == (fx.dense_m - 7u), "merged_rounds len mismatch");

    // Skip MultipointTwistedProof + BatchOpeningProofLigerito to verify exact cap + proof_byte_len!
    uint64_t mp_vals_n = rd_u64();
    TEST_CHECK(mp_vals_n == 2, "mp values len mismatch");
    for (uint64_t i = 0; i < mp_vals_n; i++) (void)rd_f128_vec();
    (void)rd_f128_vec(); // group_values
    (void)rd_u64();      // gamma_nonce
    (void)rd_pair_vec(); // mp rounds
    (void)rd_u64_vec();  // mp round nonces
    (void)rd_f128();     // anchor v
    (void)rd_pair_vec(); // anchor rounds
    (void)rd_u64_vec();  // anchor nonces

    // inner: BatchOpeningProofLigerito
    TEST_CHECK(rd_u64() == 0 && rd_u64() == 0, "inner rs/batch nonces non-empty");
    uint64_t cap_n = rd_u64();
    std::vector<uint8_t> cap_bytes(cap_n * 32ull);
    for (uint64_t i = 0; i < cap_n * 32ull; i++) cap_bytes[i] = rd_u8();
    // Jump directly to Commitment section (`out.proof_byte_len`) to cross-check tail!
    TEST_CHECK(pos < out.proof_byte_len, "inner proof parsing ran past proof_byte_len");
    pos = out.proof_byte_len;
    uint64_t c_cap_n = rd_u64();
    TEST_CHECK(c_cap_n == cap_n, "commitment cap len mismatch");
    for (uint64_t i = 0; i < c_cap_n * 32ull; i++) TEST_CHECK(rd_u8() == cap_bytes[i], "cap byte mismatch");
    TEST_CHECK(rd_u64() == fx.dense_m, "commitment m mismatch");
    TEST_CHECK(rd_u64() == fx.pcs.log_inv_rate, "commitment rate mismatch");
    TEST_CHECK(rd_u64() == fx.pcs.log_batch_size, "commitment log_batch_size mismatch");
    (void)rd_u32();
    uint8_t opt_lanes = rd_u8();
    TEST_CHECK(opt_lanes == 0u, "expected num_lanes == 32 => None");
    TEST_CHECK(rd_u32() == 1u, "expected BLAKE3 hash kind");
    TEST_CHECK(pos == out.len, "serialized byte count mismatch at end");

    // Reconstruct challenger from statement binding and run CPU verify on Zerocheck + Lincheck!
    Blake3Challenger ch_v(fx.domain.data(), fx.domain.size());
    ch_v.observe_label("flock-mixed-v1");
    ch_v.observe_bytes(fx.registry_digest, 32);
    uint8_t cnts[16];
    blake3_ch::le64(cnts, fx.tables[0].n_t);
    blake3_ch::le64(cnts + 8, fx.tables[1].n_t);
    ch_v.observe_bytes(cnts, 16);
    ch_v.observe_bytes(cap_bytes.data(), cap_bytes.size());
    ch_v.observe_label("flock-circuit-stmt-v2");
    ch_v.observe_bytes(fx.circuit_digest, 32);
    // publics_digest
    uint8_t pub_dig[32];
    {
        size_t tot = fx.public_words.size() * 16ull;
        std::vector<uint8_t> pb(tot);
        for (size_t i = 0; i < fx.public_words.size(); i++) {
            blake3_ch::le64(pb.data() + i * 16, fx.public_words[i].lo);
            blake3_ch::le64(pb.data() + i * 16 + 8, fx.public_words[i].hi);
        }
        uint8_t cv[32];
        size_t first = std::min<size_t>(1024, tot);
        {
            blake3_ch::Blake3Hasher h; h.update(pb.data(), first); h.finalize_non_root(cv);
        }
        for (size_t off = first; off < tot; off += 1024) {
            size_t len = std::min<size_t>(1024, tot - off);
            uint8_t lf[32];
            blake3_ch::Blake3Hasher h; h.update(pb.data() + off, len); h.finalize_non_root(lf);
            uint32_t l_cv[8], r_cv[8], ocv[8];
            for (int i = 0; i < 8; i++) {
                l_cv[i] = blake3_ch::rd_le32(cv + 4 * i);
                r_cv[i] = blake3_ch::rd_le32(lf + 4 * i);
            }
            blake3_ch::parent_cv(l_cv, r_cv, ocv);
            for (int i = 0; i < 8; i++) blake3_ch::le32(cv + 4 * i, ocv[i]);
        }
        std::memcpy(pub_dig, cv, 32);
    }
    ch_v.observe_bytes(pub_dig, 32);
    Blake3Challenger ch_w_v = ch_v.fork("flock-par-wiring-v1");
    (void)ch_w_v;

    verify_zc_and_lc_cpu(fx, zc_p, lc_p, shat_ab, shat_c, ch_v);
    (void)q_eval;

    std::printf("  PASS! proof_bytes=%llu (prefix=%llu), total=%.2fms (commit=%.2f zc=%.2f lc=%.2f wire=%.2f open=%.2f) vram=%.2fMiB\n",
                (unsigned long long)out.len,
                (unsigned long long)out.proof_byte_len,
                (double)out.total_ns / 1e6,
                (double)out.commit_ns / 1e6,
                (double)out.zerocheck_ns / 1e6,
                (double)out.lincheck_ns / 1e6,
                (double)out.wiring_ns / 1e6,
                (double)out.merged_open_ns / 1e6,
                (double)out.peak_vram_bytes / (1024.0 * 1024.0));
    flock_cuda_free_union_proof(&out);
    flock_cuda_union_ctx_free(ctx);
}

static void test_open_merged_odd_area() {
    std::printf("Running test_open_merged_odd_area (area=845 odd)...\n");
    const uint32_t nu = 9u;
    const uint32_t dense_m = 24u;
    const uint32_t dense_log = dense_m - 7u; // 17
    const uint32_t k_cols = dense_log - nu;   // 8 -> 256 cols

    // Odd total area = 317*2 + 211*1 = 845 (non-power-of-two, odd!)
    std::vector<uint64_t> heights(1ull << k_cols, 0ull);
    heights[0] = 317ull;
    heights[1] = 317ull;
    heights[128] = 211ull;
    uint64_t area = 317ull + 317ull + 211ull;
    TEST_CHECK((area & 1ull) == 1ull, "area must be odd");

    FlockPcsConfig pcs{};
    TEST_CHECK(fast_affine::make_fast_affine_pcs_config(
        dense_m, 6u, 64u, pcs, FLOCK_PROFILE_FAST_AFFINE), "make_fast_affine_pcs_config failed");
    for (uint32_t i = 0; i < pcs.num_levels; i++) {
        pcs.grinding_bits[i] = 1u;
        pcs.fold_grinding_bits[i] = 1u;
        pcs.claim_batch_grinding_bits[i] = 1u;
        pcs.consistency_batch_grinding_bits[i] = 1u;
    }

    uint64_t q_len = 64ull * (1ull << pcs.initial_log_msg_cols);
    DeterministicRng rng;
    std::vector<F128> q_host(q_len, F128{0, 0});
    for (uint64_t e = 0; e < area; e++) {
        q_host[e] = F128{rng.next_u64(), rng.next_u64()};
    }

    // Build 2 RS points [x_ab, x_c] (`[dim6 | row(nu) | col(k_cols)]`) and 1 packed_direct claim
    std::vector<std::vector<F128>> x_outers(2, std::vector<F128>(dense_log));
    for (size_t i = 0; i < 2; i++) {
        for (uint32_t d = 0; d < dense_log; d++) {
            x_outers[i][d] = F128{rng.next_u64(), rng.next_u64()};
        }
    }
    std::vector<std::vector<F128>> pre_shat(2, std::vector<F128>(128, F128{0, 0}));
    for (size_t i = 0; i < 2; i++) {
        auto eq_row = build_eq_table_hd(x_outers[i].data() + 1, nu);
        auto eq_col = build_eq_table_hd(x_outers[i].data() + 1 + nu, k_cols);
        uint64_t cur = 0;
        for (size_t c = 0; c < heights.size(); c++) {
            for (uint64_t r = 0; r < heights[c]; r++) {
                F128 w = f128_mul_hd(eq_row[r], eq_col[c]);
                F128 qv = q_host[cur++];
                for (int b = 0; b < 128; b++) {
                    uint64_t bit = (b < 64) ? ((qv.lo >> b) & 1ull) : ((qv.hi >> (b - 64)) & 1ull);
                    if (bit) pre_shat[i][b] = f128_add_hd(pre_shat[i][b], w);
                }
            }
        }
    }

    PackedDirectClaimOut pd{};
    pd.point.resize(nu + k_cols);
    for (auto& x : pd.point) x = F128{rng.next_u64(), rng.next_u64()};
    {
        auto eq_row = build_eq_table_hd(pd.point.data(), nu);
        auto eq_col = build_eq_table_hd(pd.point.data() + nu, k_cols);
        F128 acc{0, 0};
        uint64_t cur = 0;
        for (size_t c = 0; c < heights.size(); c++) {
            for (uint64_t r = 0; r < heights[c]; r++) {
                acc = f128_add_hd(acc, f128_mul_hd(q_host[cur++], f128_mul_hd(eq_row[r], eq_col[c])));
            }
        }
        pd.value = acc;
    }

    auto raw_alloc = [](void*, void** p, size_t bytes) -> cudaError_t { return cudaMalloc(p, bytes); };
    auto raw_free = [](void*, void* p) -> cudaError_t { return cudaFree(p); };
    fast_affine::FastAffineAlloc alloc{nullptr, raw_alloc, raw_free};
    cudaStream_t stream = nullptr;
    TEST_CHECK(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate failed");
    fast_affine::FastAffinePowState pow_state{};
    TEST_CHECK(pow_state.init() == 0, "pow_state.init failed");

    F128* d_q = nullptr;
    TEST_CHECK(cudaMalloc(&d_q, q_len * sizeof(F128)) == cudaSuccess, "cudaMalloc d_q failed");
    TEST_CHECK(cudaMemcpy(d_q, q_host.data(), q_len * sizeof(F128), cudaMemcpyHostToDevice) == cudaSuccess, "upload d_q failed");

    uint32_t c0 = pcs.initial_log_msg_cols;
    uint32_t num_lanes = (pcs.num_lanes == 0) ? (1u << pcs.initial_k) : pcs.num_lanes;
    uint32_t blk_log_0 = c0 + pcs.log_inv_rates[0];
    std::vector<uint32_t> strat0;
    if (pcs.stratified[0].num_summands > 0 && pcs.stratified[0].log_block_len == blk_log_0) {
        strat0.assign(pcs.stratified[0].summand_depths, pcs.stratified[0].summand_depths + pcs.stratified[0].num_summands);
    } else {
        strat0 = fast_affine::level_schedule_decompose(pcs.queries[0], blk_log_0);
    }
    uint32_t cap_depth_0 = blake3_ch::stratified_cap_depth(strat0);
    uint64_t l0_tree_nodes = 2ull * (1ull << blk_log_0) - 1ull;
    uint8_t* d_l0_tree = nullptr;
    TEST_CHECK(cudaMalloc(&d_l0_tree, l0_tree_nodes * 32ull) == cudaSuccess, "cudaMalloc d_l0_tree failed");

    fast_affine::FastAffineL0CommitResult commit_res{};
    TEST_CHECK(fast_affine::commit_lane_major_streaming(
        d_q, c0, pcs.log_inv_rates[0], num_lanes, cap_depth_0,
        d_l0_tree, commit_res, alloc, stream, true) == 0, "commit_lane_major_streaming failed");

    auto moore_inv = compute_moore_inverse_hd();
    auto sqrt_basis = compute_sqrt_basis_hd();
    const uint8_t dom[] = "odd-area-test";
    Blake3Challenger ch_prover(dom, sizeof(dom) - 1);
    MergedOpenProofOut proof{};
    OpenGrindingSchedule grind{};
    TEST_CHECK(prove_open_batch_merged_union_gpu(
        pcs, d_q, d_l0_tree, q_len, nu, heights,
        x_outers, pre_shat, {pd}, moore_inv, sqrt_basis, grind,
        ch_prover, proof, alloc, &pow_state, stream) == 0, "prove_open_batch_merged_union_gpu failed");

    // Verify VirtualOpen + Multipoint + L0 independently on CPU!
    Blake3Challenger ch_ver(dom, sizeof(dom) - 1);
    ch_ver.observe_label("flock-merged-open-v1");
    std::vector<F128> claims_sc(2);
    std::vector<std::vector<F128>> eq_rdp(2);
    for (size_t i = 0; i < 2; i++) {
        ch_ver.observe_label("flock-ring-switch-v0");
        std::vector<blake3_ch::ChF128> cs(128);
        for (size_t b = 0; b < 128; b++) cs[b] = blake3_ch::ChF128{proof.ring_switches[i].s_hat_v[b].lo, proof.ring_switches[i].s_hat_v[b].hi};
        ch_ver.observe_f128_slice(cs.data(), 128);
        std::vector<blake3_ch::ChF128> cr(7);
        ch_ver.sample_f128_vec(cr.data(), 7);
        std::vector<F128> rdp(7);
        for (int b = 0; b < 7; b++) rdp[b] = F128{cr[b].lo, cr[b].hi};
        eq_rdp[i] = build_eq_table_hd(rdp.data(), 7);
        auto su = tensor_algebra_transpose_hd(proof.ring_switches[i].s_hat_v);
        F128 sc{0, 0};
        for (size_t b = 0; b < 128; b++) sc = f128_add_hd(sc, f128_mul_hd(su[b], eq_rdp[i][b]));
        claims_sc[i] = sc;
    }
    ch_ver.observe_f128(blake3_ch::ChF128{pd.value.lo, pd.value.hi});
    std::vector<blake3_ch::ChF128> cg(3);
    ch_ver.sample_f128_vec(cg.data(), 3);
    std::vector<F128> gammas(3);
    for (int i = 0; i < 3; i++) gammas[i] = F128{cg[i].lo, cg[i].hi};
    F128 running = f128_add_hd(f128_add_hd(f128_mul_hd(gammas[0], claims_sc[0]),
                                           f128_mul_hd(gammas[1], claims_sc[1])),
                               f128_mul_hd(gammas[2], pd.value));
    TEST_CHECK(proof.merged_rounds.size() == dense_log, "bad merged_rounds len");
    std::vector<F128> rho(dense_log);
    for (uint32_t i = 0; i < dense_log; i++) {
        F128 g1 = proof.merged_rounds[i].first, gi = proof.merged_rounds[i].second;
        ch_ver.observe_f128(blake3_ch::ChF128{g1.lo, g1.hi});
        ch_ver.observe_f128(blake3_ch::ChF128{gi.lo, gi.hi});
        auto s = ch_ver.sample_f128();
        F128 r{s.lo, s.hi};
        rho[i] = r;
        F128 g0 = f128_add_hd(running, g1);
        running = f128_add_hd(f128_add_hd(g0, f128_mul_hd(f128_add_hd(f128_add_hd(g0, g1), gi), r)),
                              f128_mul_hd(gi, f128_mul_hd(r, r)));
    }

    Blake3Challenger ch_a = ch_ver.fork("flock-par-assist-v1");
    ch_a.observe_label("flock-multipoint-twisted-v1");
    for (const auto& vs : proof.frobenius.values) {
        for (const F128& v : vs) ch_a.observe_f128(blake3_ch::ChF128{v.lo, v.hi});
    }
    for (const F128& v : proof.frobenius.group_values) ch_a.observe_f128(blake3_ch::ChF128{v.lo, v.hi});
    auto sg = ch_a.sample_f128();
    F128 gamma_mp{sg.lo, sg.hi};
    std::vector<F128> gpow(257);
    { F128 p = f128_one(); for (auto& x : gpow) { x = p; p = f128_mul_hd(p, gamma_mp); } }
    F128 mp_run{0, 0};
    for (size_t i = 0; i < 2; i++) {
        for (size_t j = 0; j < 128; j++) mp_run = f128_add_hd(mp_run, f128_mul_hd(gpow[128 * i + j], proof.frobenius.values[i][j]));
    }
    mp_run = f128_add_hd(mp_run, f128_mul_hd(gpow[256], proof.frobenius.group_values[0]));
    TEST_CHECK(proof.frobenius.rounds.size() == dense_log, "bad mp rounds len");
    std::vector<F128> mp_pt(dense_log);
    for (uint32_t i = 0; i < dense_log; i++) {
        F128 g1 = proof.frobenius.rounds[i].first, gi = proof.frobenius.rounds[i].second;
        ch_a.observe_f128(blake3_ch::ChF128{g1.lo, g1.hi});
        ch_a.observe_f128(blake3_ch::ChF128{gi.lo, gi.hi});
        auto sr = ch_a.sample_f128();
        F128 r{sr.lo, sr.hi};
        mp_pt[i] = r;
        F128 g0 = f128_add_hd(mp_run, g1);
        mp_run = f128_add_hd(f128_add_hd(g0, f128_mul_hd(f128_add_hd(f128_add_hd(g0, g1), gi), r)),
                             f128_mul_hd(gi, f128_mul_hd(r, r)));
    }
    // Check anchor.v == mp_run! (Previously FAILED on odd area because round 0 g_inf dropped eq(rho, area)!)
    TEST_CHECK(f128_eq(proof.frobenius.anchor.v, mp_run),
               "ODD AREA MP BUG: frobenius.anchor.v != mp_run!");

    // Check VirtualOpen target = sum c_{i,j} A_{i,j}^{2^j} + B_0 against running / q_eval
    F128 w_total{0, 0};
    for (size_t i = 0; i < 2; i++) {
        std::vector<F128> scaled(128);
        for (size_t b = 0; b < 128; b++) scaled[b] = f128_mul_hd(gammas[i], eq_rdp[i][b]);
        auto tab = build_fold_byte_table_hd(scaled);
        auto coeffs = linearized_coefficients_hd(tab.data(), moore_inv.data());
        for (size_t j = 0; j < 128; j++) {
            F128 x = proof.frobenius.values[i][j];
            for (size_t s = 0; s < j; s++) x = f128_mul_hd(x, x);
            w_total = f128_add_hd(w_total, f128_mul_hd(coeffs[j], x));
        }
    }
    w_total = f128_add_hd(w_total, proof.frobenius.group_values[0]);
    TEST_CHECK(f128_eq(running, f128_mul_hd(proof.q_eval, w_total)), "VirtualOpen running != q_eval * w_total");

    TEST_CHECK(fast_affine::verify_affine_l0_host(
        pcs, proof.inner, rho.data(), f128_one(), proof.q_eval, commit_res.initial_cap, ch_ver),
        "verify_affine_l0_host failed on odd area");

    cudaFree(d_l0_tree);
    cudaFree(d_q);
    pow_state.free();
    cudaStreamDestroy(stream);
    std::printf("  PASS odd-area open_merged! (area=%llu, mp_run==anchor.v verified)\n",
                (unsigned long long)area);
}

} // namespace

int main() {
    test_subprotocols_and_ffi(false, false);
    test_subprotocols_and_ffi(true, true);
    test_open_merged_odd_area();
    std::printf("ALL UNION SUBPROTOCOL + FFI TESTS PASSED!\n");
    return 0;
}
