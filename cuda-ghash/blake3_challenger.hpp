// Host-side BLAKE3 Fiat-Shamir challenger — exact port of
// crates/flock-transcript/src/challenger.rs (FsChallenger with FsState::Blake3).
//
// Pure host C++17 (no CUDA dependency), matching challenger.hpp's role for the
// legacy SHA-256 pipeline.
//
// Framing (transcript-v2, 16-byte word-aligned):
//   * Every op absorbs a 16-byte header: [op][kind][0;6][len u64 LE].
//   * Byte payloads are zero-padded up to a multiple of 16.
//   * Sampling absorbs OP_SQUEEZE header, clones the live BLAKE3 Hasher,
//     and fills challenge bytes from its XOF (finalize_xof().fill(out)).
//   * Supports fork / fork_from_seed / merge_child and BLAKE3 PoW verification
//     + host fallback grinding (both leading-zero-bits and below-target).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace blake3_ch {

struct ChF128 { uint64_t lo, hi; };
struct ChF256 { ChF128 c0, c1; };

static constexpr uint32_t IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};

static constexpr uint32_t FLAG_CHUNK_START = 1u << 0;
static constexpr uint32_t FLAG_CHUNK_END   = 1u << 1;
static constexpr uint32_t FLAG_PARENT      = 1u << 2;
static constexpr uint32_t FLAG_ROOT        = 1u << 3;

static constexpr uint8_t OP_DOMAIN  = 0x01;
static constexpr uint8_t OP_LABEL   = 0x02;
static constexpr uint8_t OP_OBSERVE = 0x03;
static constexpr uint8_t OP_SQUEEZE = 0x04;
static constexpr uint8_t OP_BYTES   = 0x05;

static constexpr uint8_t KIND_SCALAR = 0x01;
static constexpr uint8_t KIND_SLICE  = 0x02;

inline void le64(uint8_t* b, uint64_t v) {
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)(v >> (8 * i));
}

inline uint64_t rd_le64(const uint8_t* b) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)b[i] << (8 * i);
    return v;
}

inline uint32_t rd_le32(const uint8_t* b) {
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
           ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

inline void le32(uint8_t* b, uint32_t v) {
    b[0] = (uint8_t)(v);
    b[1] = (uint8_t)(v >> 8);
    b[2] = (uint8_t)(v >> 16);
    b[3] = (uint8_t)(v >> 24);
}

inline uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

inline void g_fn(uint32_t v[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    v[a] = v[a] + v[b] + mx;
    v[d] = rotr32(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = rotr32(v[b] ^ v[c], 12);
    v[a] = v[a] + v[b] + my;
    v[d] = rotr32(v[d] ^ v[a], 8);
    v[c] = v[c] + v[d];
    v[b] = rotr32(v[b] ^ v[c], 7);
}

inline void compress_16(const uint32_t cv[8], const uint32_t block_words[16],
                        uint64_t counter, uint32_t block_len, uint32_t flags,
                        uint32_t out[16]) {
    uint32_t v[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        IV[0], IV[1], IV[2], IV[3],
        (uint32_t)counter, (uint32_t)(counter >> 32), block_len, flags,
    };
    uint32_t m[16];
    for (int i = 0; i < 16; i++) m[i] = block_words[i];

    for (int r = 0; r < 7; r++) {
        g_fn(v, 0, 4,  8, 12, m[0],  m[1]);
        g_fn(v, 1, 5,  9, 13, m[2],  m[3]);
        g_fn(v, 2, 6, 10, 14, m[4],  m[5]);
        g_fn(v, 3, 7, 11, 15, m[6],  m[7]);
        g_fn(v, 0, 5, 10, 15, m[8],  m[9]);
        g_fn(v, 1, 6, 11, 12, m[10], m[11]);
        g_fn(v, 2, 7,  8, 13, m[12], m[13]);
        g_fn(v, 3, 4,  9, 14, m[14], m[15]);
        if (r + 1 < 7) {
            uint32_t t[16] = {
                m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13],
                m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8],
            };
            for (int i = 0; i < 16; i++) m[i] = t[i];
        }
    }
    for (int i = 0; i < 8; i++) {
        out[i]     = v[i] ^ v[i + 8];
        out[i + 8] = v[i + 8] ^ cv[i];
    }
}

inline void compress_8(const uint32_t cv[8], const uint32_t block_words[16],
                       uint64_t counter, uint32_t block_len, uint32_t flags,
                       uint32_t out_cv[8]) {
    uint32_t out16[16];
    compress_16(cv, block_words, counter, block_len, flags, out16);
    for (int i = 0; i < 8; i++) out_cv[i] = out16[i];
}

struct Blake3Output {
    uint32_t cv[8];
    uint32_t block_words[16];
    uint64_t counter;
    uint32_t block_len;
    uint32_t flags;

    void chaining_value(uint32_t out[8]) const {
        compress_8(cv, block_words, counter, block_len, flags, out);
    }

    void root_output_bytes(uint8_t* out, size_t out_len) const {
        size_t off = 0;
        uint64_t out_blk = 0;
        while (off < out_len) {
            uint32_t words[16];
            compress_16(cv, block_words, out_blk, block_len, flags | FLAG_ROOT, words);
            uint8_t blk[64];
            for (int i = 0; i < 16; i++) le32(blk + 4 * i, words[i]);
            size_t take = std::min<size_t>(64, out_len - off);
            memcpy(out + off, blk, take);
            off += take;
            out_blk++;
        }
    }
};

inline Blake3Output parent_output(const uint32_t left_cv[8], const uint32_t right_cv[8]) {
    Blake3Output out;
    for (int i = 0; i < 8; i++) {
        out.cv[i] = IV[i];
        out.block_words[i]     = left_cv[i];
        out.block_words[i + 8] = right_cv[i];
    }
    out.counter   = 0;
    out.block_len = 64;
    out.flags     = FLAG_PARENT;
    return out;
}

inline void parent_cv(const uint32_t left_cv[8], const uint32_t right_cv[8], uint32_t out_cv[8]) {
    parent_output(left_cv, right_cv).chaining_value(out_cv);
}

struct Blake3ChunkState {
    uint32_t cv[8];
    uint64_t chunk_counter;
    uint8_t  buf[64];
    uint8_t  buf_len;
    uint8_t  blocks_compressed;

    void reset(uint64_t counter) {
        for (int i = 0; i < 8; i++) cv[i] = IV[i];
        chunk_counter = counter;
        memset(buf, 0, sizeof(buf));
        buf_len = 0;
        blocks_compressed = 0;
    }

    size_t len() const {
        return (size_t)blocks_compressed * 64 + (size_t)buf_len;
    }

    uint32_t start_flag() const {
        return (blocks_compressed == 0) ? FLAG_CHUNK_START : 0u;
    }

    void update(const uint8_t* input, size_t input_len) {
        while (input_len > 0) {
            if (buf_len == 64) {
                uint32_t m[16];
                for (int i = 0; i < 16; i++) m[i] = rd_le32(buf + 4 * i);
                compress_8(cv, m, chunk_counter, 64u, start_flag(), cv);
                blocks_compressed++;
                buf_len = 0;
                memset(buf, 0, sizeof(buf));
            }
            size_t want = 64 - (size_t)buf_len;
            size_t take = std::min(want, input_len);
            memcpy(buf + buf_len, input, take);
            buf_len = (uint8_t)(buf_len + take);
            input += take;
            input_len -= take;
        }
    }

    Blake3Output output() const {
        Blake3Output out;
        for (int i = 0; i < 8; i++) out.cv[i] = cv[i];
        uint8_t padded[64] = {0};
        memcpy(padded, buf, buf_len);
        for (int i = 0; i < 16; i++) out.block_words[i] = rd_le32(padded + 4 * i);
        out.counter   = chunk_counter;
        out.block_len = (uint32_t)buf_len;
        out.flags     = start_flag() | FLAG_CHUNK_END;
        return out;
    }
};

// Full incremental BLAKE3 hasher matching blake3::Hasher (arbitrary input len,
// non-mutating finalize / XOF / finalize_non_root).
struct Blake3Hasher {
    Blake3ChunkState chunk_state;
    uint32_t cv_stack[54][8];
    uint8_t  cv_stack_len;

    Blake3Hasher() { reset(); }

    void reset() {
        chunk_state.reset(0);
        cv_stack_len = 0;
    }

    void push_stack(const uint32_t cv[8]) {
        for (int i = 0; i < 8; i++) cv_stack[cv_stack_len][i] = cv[i];
        cv_stack_len++;
    }

    void pop_stack(uint32_t cv[8]) {
        cv_stack_len--;
        for (int i = 0; i < 8; i++) cv[i] = cv_stack[cv_stack_len][i];
    }

    void add_chunk_chaining_value(uint32_t new_cv[8], uint64_t total_chunks) {
        while ((total_chunks & 1ull) == 0ull) {
            uint32_t left[8];
            pop_stack(left);
            parent_cv(left, new_cv, new_cv);
            total_chunks >>= 1;
        }
        push_stack(new_cv);
    }

    void update(const uint8_t* input, size_t input_len) {
        while (input_len > 0) {
            if (chunk_state.len() == 1024) {
                uint32_t chunk_cv[8];
                chunk_state.output().chaining_value(chunk_cv);
                uint64_t total_chunks = chunk_state.chunk_counter + 1;
                add_chunk_chaining_value(chunk_cv, total_chunks);
                chunk_state.reset(total_chunks);
            }
            size_t want = 1024 - chunk_state.len();
            size_t take = std::min(want, input_len);
            chunk_state.update(input, take);
            input += take;
            input_len -= take;
        }
    }

    Blake3Output root_output() const {
        Blake3Output out = chunk_state.output();
        int rem = (int)cv_stack_len;
        while (rem > 0) {
            rem--;
            uint32_t right_cv[8];
            out.chaining_value(right_cv);
            out = parent_output(cv_stack[rem], right_cv);
        }
        return out;
    }

    // Non-mutating XOF finalization (matches Hasher::finalize_xof().fill()).
    void finalize(uint8_t* out, size_t out_len) const {
        if (out_len == 0) return;
        root_output().root_output_bytes(out, out_len);
    }

    // Non-mutating non-root finalization (matches Hasher::finalize_non_root()).
    void finalize_non_root(uint8_t out[32]) const {
        uint32_t cv[8];
        root_output().chaining_value(cv);
        for (int i = 0; i < 8; i++) le32(out + 4 * i, cv[i]);
    }
};

// ---- PoW helpers (exact match to challenger.rs) ----------------------------

inline uint64_t pow_target_for_bits(uint32_t bits) {
    if (bits == 0) return UINT64_MAX;
    if (bits >= 64) return 1ull;
    return 1ull << (64u - bits);
}

inline uint64_t grinding_target_for_degree(size_t degree) {
    if (degree == 0) return UINT64_MAX;
    return UINT64_MAX / (uint64_t)degree;
}

inline uint32_t pow_bits_covering(uint64_t target) {
    if (target == 0) return 64;
    return (uint32_t)__builtin_clzll((unsigned long long)target) + 1u;
}

inline bool has_leading_zero_bits(const uint8_t h[32], uint32_t bits) {
    uint32_t full_bytes = bits / 8u;
    uint32_t extra = bits % 8u;
    if (full_bytes > 32u || (full_bytes == 32u && extra > 0u)) return false;
    for (uint32_t i = 0; i < full_bytes; i++) {
        if (h[i] != 0) return false;
    }
    if (extra > 0 && (h[full_bytes] >> (8u - extra)) != 0) return false;
    return true;
}

inline bool is_below_target(const uint8_t h[32], uint64_t target) {
    uint64_t val = 0;
    for (int i = 0; i < 8; i++) val = (val << 8) | (uint64_t)h[i];
    return val < target;
}

// blake3::hash(state_digest || nonce_le || 0*24)
inline void pow_hash(const uint8_t state_digest[32], uint64_t nonce, uint8_t out[32]) {
    uint32_t m[16] = {0};
    for (int i = 0; i < 8; i++) m[i] = rd_le32(state_digest + 4 * i);
    m[8] = (uint32_t)nonce;
    m[9] = (uint32_t)(nonce >> 32);
    uint32_t cv[8];
    compress_8(IV, m, 0ull, 64u, FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT, cv);
    for (int i = 0; i < 8; i++) le32(out + 4 * i, cv[i]);
}

inline bool pow_has_leading_zero_bits(const uint8_t state_digest[32], uint64_t nonce, uint32_t bits) {
    uint8_t h[32];
    pow_hash(state_digest, nonce, h);
    return has_leading_zero_bits(h, bits);
}

inline bool pow_is_below_target(const uint8_t state_digest[32], uint64_t nonce, uint64_t target) {
    uint8_t h[32];
    pow_hash(state_digest, nonce, h);
    return is_below_target(h, target);
}

// ---- Blake3Challenger (exact match to FsChallenger::with_hash(..., Blake3)) -

struct Blake3Challenger {
    Blake3Hasher hasher;

    Blake3Challenger(const uint8_t* domain, size_t dlen) {
        absorb_header(OP_DOMAIN, 0, (uint64_t)dlen);
        absorb_padded(domain, dlen);
    }

    Blake3Challenger(const char* domain)
        : Blake3Challenger(reinterpret_cast<const uint8_t*>(domain), strlen(domain)) {}

    void absorb_header(uint8_t op, uint8_t kind, uint64_t len) {
        uint8_t h[16] = {0};
        h[0] = op;
        h[1] = kind;
        le64(h + 8, len);
        hasher.update(h, 16);
    }

    void absorb_padded(const uint8_t* b, size_t n) {
        hasher.update(b, n);
        size_t rem = n % 16;
        if (rem != 0) {
            static const uint8_t z[16] = {0};
            hasher.update(z, 16 - rem);
        }
    }

    void absorb_f128(ChF128 v) {
        uint8_t b[16];
        le64(b, v.lo);
        le64(b + 8, v.hi);
        hasher.update(b, 16);
    }

    void observe_label(const uint8_t* l, size_t n) {
        absorb_header(OP_LABEL, 0, (uint64_t)n);
        absorb_padded(l, n);
    }

    void observe_label(const char* l) {
        observe_label(reinterpret_cast<const uint8_t*>(l), strlen(l));
    }

    void observe_f128(ChF128 v) {
        absorb_header(OP_OBSERVE, KIND_SCALAR, 1);
        absorb_f128(v);
    }

    void observe_f128_slice(const ChF128* v, size_t n) {
        absorb_header(OP_OBSERVE, KIND_SLICE, (uint64_t)n);
        for (size_t i = 0; i < n; i++) absorb_f128(v[i]);
    }

    void observe_f256(ChF256 v) {
        ChF128 w[2] = {v.c0, v.c1};
        observe_f128_slice(w, 2);
    }

    void observe_bytes(const uint8_t* b, size_t n) {
        absorb_header(OP_BYTES, 0, (uint64_t)n);
        absorb_padded(b, n);
    }

    void squeeze_into(uint8_t* out, size_t n) const {
        hasher.finalize(out, n);
    }

    void state_digest(uint8_t out[32]) const {
        hasher.finalize(out, 32);
    }

    ChF128 sample_f128() {
        absorb_header(OP_SQUEEZE, KIND_SCALAR, 1);
        uint8_t buf[16];
        squeeze_into(buf, 16);
        return ChF128{rd_le64(buf), rd_le64(buf + 8)};
    }

    void sample_f128_vec(ChF128* out, size_t n) {
        absorb_header(OP_SQUEEZE, KIND_SLICE, (uint64_t)n);
        if (n == 0) return;
        std::vector<uint8_t> buf(n * 16);
        squeeze_into(buf.data(), n * 16);
        for (size_t i = 0; i < n; i++) {
            out[i] = ChF128{rd_le64(&buf[16 * i]), rd_le64(&buf[16 * i + 8])};
        }
    }

    ChF256 sample_f256() {
        ChF128 w[2];
        sample_f128_vec(w, 2);
        return ChF256{w[0], w[1]};
    }

    Blake3Challenger fork_from_seed(const ChF128 seed[2], const uint8_t* label, size_t label_len) const {
        Blake3Challenger child(label, label_len);
        child.observe_f128(seed[0]);
        child.observe_f128(seed[1]);
        return child;
    }

    Blake3Challenger fork(const uint8_t* label, size_t label_len) {
        ChF128 seed[2] = {sample_f128(), sample_f128()};
        return fork_from_seed(seed, label, label_len);
    }

    Blake3Challenger fork(const char* label) {
        return fork(reinterpret_cast<const uint8_t*>(label), strlen(label));
    }

    void merge_child(Blake3Challenger& child) {
        ChF128 d0 = child.sample_f128();
        ChF128 d1 = child.sample_f128();
        observe_f128(d0);
        observe_f128(d1);
    }

    // Host fallback PoW grinding (deterministic smallest nonce).
    uint64_t grind_pow(uint32_t bits) {
        uint8_t sd[32];
        state_digest(sd);
        uint64_t nonce = 0;
        if (bits != 0) {
            while (!pow_has_leading_zero_bits(sd, nonce, bits)) nonce++;
        }
        uint8_t nb[8];
        le64(nb, nonce);
        observe_bytes(nb, 8);
        return nonce;
    }

    bool verify_pow(uint64_t nonce, uint32_t bits) {
        uint8_t sd[32];
        state_digest(sd);
        bool ok = (bits == 0) ? (nonce == 0) : pow_has_leading_zero_bits(sd, nonce, bits);
        uint8_t nb[8];
        le64(nb, nonce);
        observe_bytes(nb, 8);
        return ok;
    }

    uint64_t grind_pow_and_sample_f128(uint32_t bits, ChF128* out) {
        uint64_t nonce = grind_pow(bits);
        *out = sample_f128();
        return nonce;
    }

    bool verify_pow_and_sample_f128(uint64_t nonce, uint32_t bits, ChF128* out) {
        if (!verify_pow(nonce, bits)) return false;
        *out = sample_f128();
        return true;
    }

    uint64_t grind_pow_below_and_sample_f128(uint64_t target, ChF128* out) {
        uint8_t sd[32];
        state_digest(sd);
        uint64_t nonce = 0;
        if (target < UINT64_MAX) {
            while (!pow_is_below_target(sd, nonce, target)) nonce++;
        }
        uint8_t nb[8];
        le64(nb, nonce);
        observe_bytes(nb, 8);
        *out = sample_f128();
        return nonce;
    }

    bool verify_pow_below_and_sample_f128(uint64_t nonce, uint64_t target, ChF128* out) {
        uint8_t sd[32];
        state_digest(sd);
        bool ok = pow_is_below_target(sd, nonce, target);
        uint8_t nb[8];
        le64(nb, nonce);
        observe_bytes(nb, 8);
        if (!ok) return false;
        *out = sample_f128();
        return true;
    }

    uint64_t grind_pow_and_sample_f128_vec(uint32_t bits, ChF128* out, size_t n) {
        uint64_t nonce = grind_pow(bits);
        sample_f128_vec(out, n);
        return nonce;
    }

    bool verify_pow_and_sample_f128_vec(uint64_t nonce, uint32_t bits, ChF128* out, size_t n) {
        if (!verify_pow(nonce, bits)) return false;
        sample_f128_vec(out, n);
        return true;
    }
};

// ---- Stratified query helpers (matching challenger.hpp & stratified.rs) ---

inline std::vector<uint32_t> stratified_depths(size_t queries, uint32_t log_block_len) {
    std::vector<uint32_t> out;
    size_t rem = queries;
    while (rem > 0) {
        uint32_t c = 63u - (uint32_t)__builtin_clzll((unsigned long long)rem);
        if (c > log_block_len) c = log_block_len;
        out.push_back(c);
        rem -= (size_t)1 << c;
    }
    return out;
}

inline uint32_t stratified_cap_depth(const std::vector<uint32_t>& depths) {
    return depths.empty() ? 0 : depths[0];
}

inline std::vector<size_t> stratified_queries_from_words(
    uint32_t log_block_len,
    const std::vector<uint32_t>& depths,
    const ChF128* words,
    size_t n_words)
{
    std::vector<size_t> out;
    out.reserve(n_words);
    size_t w = 0;
    for (uint32_t c : depths) {
        uint32_t lo_bits = log_block_len - c;
        size_t mask = (lo_bits >= 64) ? ~(size_t)0 : (((size_t)1 << lo_bits) - 1);
        for (size_t s = 0; s < ((size_t)1 << c); s++) {
            out.push_back((s << lo_bits) | ((size_t)words[w].lo & mask));
            w++;
        }
    }
    if (w != n_words) out.clear();
    return out;
}

inline uint64_t grind_and_sample_stratified_queries(
    Blake3Challenger& ch,
    uint32_t bits,
    uint32_t log_block_len,
    size_t count,
    const std::vector<uint32_t>& depths,
    std::vector<size_t>& queries_out)
{
    std::vector<ChF128> words(count);
    uint64_t nonce = ch.grind_pow_and_sample_f128_vec(bits, words.data(), count);
    queries_out = stratified_queries_from_words(log_block_len, depths, words.data(), count);
    return nonce;
}

} // namespace blake3_ch

using blake3_ch::Blake3Challenger;
using blake3_ch::Blake3Hasher;
