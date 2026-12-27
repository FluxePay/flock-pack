// Union Circuit GPU Prover FFI Entrypoint (M3: cuda-ghash/union_prove_ffi.cu)
//
// Implements the frozen C ABI declared in `cuda-ghash/union_ffi.h`:
//   * flock_cuda_union_abi_version
//   * flock_cuda_union_ctx_create
//   * flock_cuda_union_ctx_free
//   * flock_cuda_prove_union_circuit
//   * flock_cuda_free_union_proof
//
// Architecture invariants:
//   * No global single-circuit `std::once_flag` caching: all resident CSRs,
//     twiddles, tables, DeviceArena, FastAffinePowState, and stream live inside
//     the opaque `FlockUnionGpuContext`.
//   * Compiled with `-rdc=true -Xcompiler -fPIC -dc` and linked with `fast_affine_pcs.o`.
//     Never includes `blake3_merkle.cuh` or `blake3_pow.cuh` directly; delegates all
//     L0/L1..L4 PCS, eq-build, and GPU PoW grinding to `fast_affine::*`.
//   * Executes Phases 1 -> 2 -> 3 -> 4 sequentially on GPU within the 32 GiB VRAM budget,
//     freeing each phase's transient allocations before entering the next phase.

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#include "blake3_challenger.hpp"
#include "blake3_witness.cuh"
#include "f128.cuh"
#include "fast_affine_ntt.cuh"
#include "fast_affine_pcs.cuh"
#include "fp64_ext2_slot_dot_witness.cuh"
#include "fp64_mul_witness.cuh"
#include "fp64_slot_dot_witness.cuh"
#include "gpu_pack.cuh"
#include "keccak_witness.cuh"
#include "lincheck_union.cuh"
#include "ntt_host.hpp"
#include "open_merged_union.cuh"
#include "product_gkr.cuh"
#include "union_ffi.h"
#include "zerocheck_union.cuh"

namespace {

inline void write_err(char* buf, uint32_t cap, const char* msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg ? msg : "unknown error");
}

// Per-context coalescing 256-byte aligned device memory arena.
// Thread-safe per context; tracks live and peak allocated device bytes accurately.
struct ContextDeviceArena {
    struct Block {
        void* ptr = nullptr;
        size_t size = 0;
        bool free = false;
    };

    std::mutex mu;
    std::vector<Block> blocks;
    std::map<void*, size_t> active_sizes;
    size_t live_bytes = 0;
    size_t peak_bytes = 0;
    size_t persistent_bytes = 0;

    static size_t align256(size_t n) {
        return (n == 0) ? 256ull : ((n + 255ull) & ~255ull);
    }

    void reset_peak_to_current() {
        std::lock_guard<std::mutex> lk(mu);
        peak_bytes = live_bytes;
    }

    uint64_t get_peak_bytes() {
        std::lock_guard<std::mutex> lk(mu);
        return (uint64_t)peak_bytes;
    }

    void* alloc(size_t bytes) {
        size_t req = align256(bytes);
        std::lock_guard<std::mutex> lk(mu);

        // Best-fit free block search
        size_t best_idx = blocks.size();
        for (size_t i = 0; i < blocks.size(); i++) {
            if (blocks[i].free && blocks[i].size >= req) {
                if (best_idx == blocks.size() || blocks[i].size < blocks[best_idx].size) {
                    best_idx = i;
                }
            }
        }
        if (best_idx < blocks.size()) {
            blocks[best_idx].free = false;
            void* p = blocks[best_idx].ptr;
            size_t sz = blocks[best_idx].size;
            active_sizes[p] = sz;
            live_bytes += sz;
            if (live_bytes > peak_bytes) peak_bytes = live_bytes;
            return p;
        }

        void* raw = nullptr;
        cudaError_t e = cudaMalloc(&raw, req);
        if (e != cudaSuccess) {
            // Reclaim cached free blocks if VRAM is tight, then retry cudaMalloc
            for (size_t i = 0; i < blocks.size();) {
                if (blocks[i].free) {
                    cudaFree(blocks[i].ptr);
                    blocks[i] = blocks.back();
                    blocks.pop_back();
                } else {
                    i++;
                }
            }
            e = cudaMalloc(&raw, req);
            if (e != cudaSuccess) return nullptr;
        }
        blocks.push_back(Block{raw, req, false});
        active_sizes[raw] = req;
        live_bytes += req;
        if (live_bytes > peak_bytes) peak_bytes = live_bytes;
        return raw;
    }

    void free(void* ptr) {
        if (!ptr) return;
        std::lock_guard<std::mutex> lk(mu);
        auto it = active_sizes.find(ptr);
        if (it == active_sizes.end()) {
            cudaFree(ptr);
            return;
        }
        size_t sz = it->second;
        active_sizes.erase(it);
        if (live_bytes >= sz) live_bytes -= sz;
        else live_bytes = 0;

        for (size_t i = 0; i < blocks.size(); i++) {
            if (blocks[i].ptr == ptr) {
                blocks[i].free = true;
                return;
            }
        }
        cudaFree(ptr);
    }

    size_t free_cache_bytes() {
        std::lock_guard<std::mutex> lk(mu);
        size_t total = 0;
        for (const auto& b : blocks) {
            if (b.free) total += b.size;
        }
        return total;
    }

    void release_transient_cache() {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0; i < blocks.size();) {
            if (blocks[i].free) {
                cudaFree(blocks[i].ptr);
                blocks[i] = blocks.back();
                blocks.pop_back();
            } else {
                i++;
            }
        }
    }

    void destroy_all() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& b : blocks) {
            if (b.ptr) cudaFree(b.ptr);
        }
        blocks.clear();
        active_sizes.clear();
        live_bytes = 0;
        peak_bytes = 0;
    }
};

cudaError_t arena_alloc_cb(void* user, void** out_ptr, size_t bytes) {
    if (!out_ptr) return cudaErrorInvalidValue;
    void* p = reinterpret_cast<ContextDeviceArena*>(user)->alloc(bytes);
    *out_ptr = p;
    return p ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t arena_free_cb(void* user, void* ptr) {
    reinterpret_cast<ContextDeviceArena*>(user)->free(ptr);
    return cudaSuccess;
}

// Compute BLAKE3 publics_digest matching union.rs::publics_digest.
// Zero-copy (no 52 MiB byte buffer) and multi-threaded across independent 1024-byte
// leaf chunks (64 FlockF128 words = 1024 bytes), followed by exact left-fold parent_cv.
void compute_publics_digest(const FlockF128* public_words, uint64_t num_words, uint8_t out[32]) {
    if (!public_words || num_words == 0) {
        std::memset(out, 0, 32);
        return;
    }
    const uint64_t num_chunks = (num_words + 63ull) / 64ull;
    auto hash_chunk = [public_words, num_words](uint64_t c, uint8_t dst[32]) {
        const uint64_t w0 = c * 64ull;
        const uint64_t wn = std::min<uint64_t>(64ull, num_words - w0);
        uint8_t buf[1024];
        for (uint64_t i = 0; i < wn; ++i) {
            blake3_ch::le64(buf + i * 16ull, public_words[w0 + i].lo);
            blake3_ch::le64(buf + i * 16ull + 8ull, public_words[w0 + i].hi);
        }
        blake3_ch::Blake3Hasher h;
        h.update(buf, (size_t)(wn * 16ull));
        h.finalize_non_root(dst);
    };
    if (num_chunks == 1ull) {
        hash_chunk(0ull, out);
        return;
    }

    std::vector<uint8_t> leaf_cvs((size_t)num_chunks * 32ull);
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n_threads = (num_chunks >= 256ull)
        ? std::min<unsigned>(std::max<unsigned>(1u, hw), 8u)
        : 1u;

    if (n_threads <= 1u) {
        for (uint64_t c = 0; c < num_chunks; ++c) {
            hash_chunk(c, leaf_cvs.data() + (size_t)c * 32ull);
        }
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_threads - 1u);
        const uint64_t per = (num_chunks + n_threads - 1ull) / n_threads;
        for (unsigned t = 1u; t < n_threads; ++t) {
            const uint64_t c0 = (uint64_t)t * per;
            if (c0 >= num_chunks) break;
            const uint64_t c1 = std::min<uint64_t>(num_chunks, c0 + per);
            workers.emplace_back([&, c0, c1]() {
                for (uint64_t c = c0; c < c1; ++c) {
                    hash_chunk(c, leaf_cvs.data() + (size_t)c * 32ull);
                }
            });
        }
        const uint64_t c1_main = std::min<uint64_t>(num_chunks, per);
        for (uint64_t c = 0; c < c1_main; ++c) {
            hash_chunk(c, leaf_cvs.data() + (size_t)c * 32ull);
        }
        for (auto& w : workers) w.join();
    }

    uint32_t cv[8];
    for (int i = 0; i < 8; ++i) {
        cv[i] = blake3_ch::rd_le32(leaf_cvs.data() + 4 * i);
    }
    for (uint64_t c = 1ull; c < num_chunks; ++c) {
        const uint8_t* leaf = leaf_cvs.data() + (size_t)c * 32ull;
        uint32_t r_cv[8], out_cv[8];
        for (int i = 0; i < 8; ++i) r_cv[i] = blake3_ch::rd_le32(leaf + 4 * i);
        blake3_ch::parent_cv(cv, r_cv, out_cv);
        for (int i = 0; i < 8; ++i) cv[i] = out_cv[i];
    }
    for (int i = 0; i < 8; ++i) blake3_ch::le32(out + 4 * i, cv[i]);
}

// RAII background task that computes `publics_digest` overlapped with GPU gpack + L0 commit.
struct AsyncPublicsDigest {
    uint8_t digest[32]{};
    std::thread worker;
    bool started = false;

    void start(const FlockF128* public_words, uint64_t num_words) {
        if (started) return;
        started = true;
        if (!public_words || num_words < 256ull) {
            compute_publics_digest(public_words, num_words, digest);
            return;
        }
        worker = std::thread([this, public_words, num_words]() {
            compute_publics_digest(public_words, num_words, digest);
        });
    }

    void finish(uint8_t out[32]) {
        if (worker.joinable()) worker.join();
        std::memcpy(out, digest, 32);
    }

    ~AsyncPublicsDigest() {
        if (worker.joinable()) worker.join();
    }
};

// Bincode v1 fixint + little-endian writer matching bincode::DefaultOptions::new().with_fixint_encoding().with_little_endian()
struct BincodeWriter {
    std::vector<uint8_t>& buf;

    void u8(uint8_t v) { buf.push_back(v); }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; i++) buf.push_back((uint8_t)(v >> (8 * i)));
    }
    void f128(F128 v) {
        u64(v.lo);
        u64(v.hi);
    }
    void f128_vec(const std::vector<F128>& v) {
        u64(v.size());
        for (const F128& x : v) f128(x);
    }
    void f128_pair_vec(const std::vector<std::pair<F128, F128>>& v) {
        u64(v.size());
        for (const auto& p : v) { f128(p.first); f128(p.second); }
    }
    void u64_vec(const std::vector<uint64_t>& v) {
        u64(v.size());
        for (uint64_t x : v) u64(x);
    }

    void write_zerocheck(const flock_union::ZerocheckProofOut& zc) {
        f128_vec(zc.round1_ab);
        f128_vec(zc.round1_c);
        f128_pair_vec(zc.multilinear_rounds);
        f128(zc.final_a_eval);
        f128(zc.final_b_eval);
        f128(zc.final_c_eval);
        u64_vec(zc.grinding_nonces);
    }

    void write_lincheck(const flock_union::LincheckProofOut& lc) {
        f128_pair_vec(lc.rounds);
        f128_vec(lc.z_partial);
        f128_pair_vec(lc.matrix_evals);
        u64_vec(lc.grinding_nonces);
    }

    void write_wiring(const flock_union::WiringProofOut& wp) {
        const auto& g = wp.gkr;
        f128(g.top_lhs);
        f128(g.top_rhs);
        u64(g.layers.size());
        for (const auto& l : g.layers) {
            f128_pair_vec(l.rounds);
            f128(l.vl0);
            f128(l.vl1);
            f128(l.vr0);
            f128(l.vr1);
        }
        f128(g.f_eval);
        f128(g.g_eval);
        f128(g.s_sigma_eval);
        u64_vec(g.grinding_nonces);
        f128_vec(wp.gather);
    }

    void write_merged_open(const flock_union::MergedOpenProofOut& om) {
        u64(om.ring_switches.size());
        for (const auto& rs : om.ring_switches) {
            f128_vec(rs.s_hat_v);
            u64(rs.grinding_nonce);
        }
        u64_vec(om.batching_nonces);
        f128_pair_vec(om.merged_rounds);
        u64_vec(om.merged_round_nonces);
        f128(om.q_eval);

        // MultipointTwistedProof
        const auto& mp = om.frobenius;
        u64(mp.values.size());
        for (const auto& v : mp.values) f128_vec(v);
        f128_vec(mp.group_values);
        u64(mp.gamma_grinding_nonce);
        f128_pair_vec(mp.rounds);
        u64_vec(mp.round_grinding_nonces);
        // FrobeniusAssistProof
        f128(mp.anchor.v);
        f128_pair_vec(mp.anchor.rounds);
        u64_vec(mp.anchor.grinding_nonces);

        // inner: BatchOpeningProofLigerito
        fast_affine::serialize_batch_opening_proof_from_affine(om.inner, buf);
    }
};

} // namespace

struct FlockUnionGpuContext {
    int32_t device_id = -1;
    size_t vram_total = 0;
    int max_smem_optin = 49152;
    int sm_count = 64;
    int l2_bytes = 0;
    ContextDeviceArena arena;
    fast_affine::FastAffineAlloc alloc{};
    fast_affine::FastAffinePowState pow_state;
    static constexpr int PACK_STREAMS = 10;
    static constexpr int GATE_PACK_STREAMS = 4;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t pack_streams[PACK_STREAMS]{};
    cudaEvent_t chunk_done[2] = {nullptr, nullptr};
    cudaEvent_t upload_done = nullptr;
    cudaEvent_t pub_upload_done = nullptr;
    cudaEvent_t pack_ready_ev = nullptr;
    cudaEvent_t smem_done_ev[PACK_STREAMS]{};
    cudaEvent_t pack_done_ev[PACK_STREAMS]{};
    FlockF128* h_pinned_q[2] = {nullptr, nullptr};
    uint64_t pinned_q_cap = 0;
    uint8_t* h_pinned_pack = nullptr;
    size_t pinned_pack_bytes = 0;
    FlockF128* h_pinned_public = nullptr;
    uint64_t pinned_public_cap = 0;
    FlockBlake3Input* h_pinned_b3 = nullptr;
    uint64_t pinned_b3_cap = 0;
    flock_union::DevBuf<FlockBlake3Input> d_b3_in;
    uint64_t d_b3_in_cap = 0;
    FlockKeccakInput* h_pinned_keccak = nullptr;
    uint64_t pinned_keccak_cap = 0;
    flock_union::DevBuf<FlockKeccakInput> d_keccak_in;
    uint64_t d_keccak_in_cap = 0;

    template <typename T>
    struct PinnedDevBuf {
        T* h_pinned = nullptr;
        uint64_t pinned_cap = 0;
        flock_union::DevBuf<T> d_buf;
        uint64_t d_cap = 0;

        void free_all() {
            d_buf.reset();
            d_cap = 0;
            if (h_pinned) {
                cudaFreeHost(h_pinned);
                h_pinned = nullptr;
                pinned_cap = 0;
            }
        }

        int32_t ensure(fast_affine::FastAffineAlloc& alloc, uint64_t need) {
            if (need == 0) return FLOCK_CUDA_OK;
            if (pinned_cap < need) {
                if (h_pinned) {
                    cudaFreeHost(h_pinned);
                    h_pinned = nullptr;
                    pinned_cap = 0;
                }
                if (cudaHostAlloc(&h_pinned, (size_t)need * sizeof(T), cudaHostAllocWriteCombined) != cudaSuccess) {
                    return FLOCK_CUDA_ERR_OOM;
                }
                pinned_cap = need;
            }
            if (d_cap < need) {
                d_buf.reset();
                d_cap = 0;
                if (int rc = d_buf.allocate(alloc, need)) {
                    return rc;
                }
                d_cap = need;
            }
            return FLOCK_CUDA_OK;
        }
    };
    PinnedDevBuf<FlockFp64MulInput> fp64_mul_buf;
    PinnedDevBuf<FlockFp64Mul2Input> fp64_mul2_buf;
    PinnedDevBuf<FlockFp64Ext2MulInput> fp64_ext2_mul_buf;
    PinnedDevBuf<FlockFp64SlotDotRow> fp64_sd_rows_buf;
    PinnedDevBuf<FlockFp64SlotDotChunk> fp64_sd_chunks_buf;
    PinnedDevBuf<FlockFp64Ext2SlotDotRow> fp64_e2sd_rows_buf;
    PinnedDevBuf<FlockFp64Ext2SlotDotWChunk> fp64_e2sd_wchunks_buf;
    PinnedDevBuf<FlockFp64Ext2SlotDotXChunk> fp64_e2sd_xchunks_buf;

    struct PackProgramBufs {
        flock_union::DevBuf<flock_union::PackedGate16> gates;
        flock_union::DevBuf<uint16_t> sources;
        flock_union::DevBuf<uint16_t> in_to_reg;
        flock_union::DevBuf<flock_union::GpuPackSubblockDesc> subblocks;
        flock_union::DevBuf<uint16_t> sb_in_words;
        flock_union::DevBuf<uint16_t> sb_in_map;
        flock_union::DevBuf<uint32_t> zero_quarters;
    };
    std::vector<PackProgramBufs> pack_prog_bufs;
    std::vector<flock_union::GpuPackProgramDev> pack_progs;

    // Dimensions & statement metadata
    uint32_t nu = 0;
    uint32_t m_total = 0;
    uint32_t m_bool = 0;
    uint32_t dense_m = 0;
    uint64_t dense_words = 0;
    uint64_t committed_words = 0;
    uint8_t registry_digest[32]{};
    uint8_t circuit_digest[32]{};
    std::vector<uint8_t> domain;

    // Resident GPU CSRs/CSCs and compiled word-level shift-mask schedules for boolean tables
    struct TableBuffers {
        flock_union::DevBuf<uint32_t> a_row_ptr, a_col_idx, a_csc_col_ptr, a_csc_row_idx;
        flock_union::DevBuf<uint32_t> b_row_ptr, b_col_idx, b_csc_col_ptr, b_csc_row_idx;
        flock_union::DevBuf<uint32_t> ab_col_group_ptr;
        flock_union::DevBuf<flock_union::AbHalfGroup> ab_groups;
        flock_union::DevBuf<flock_union::AbShiftOp> ab_ops;
    };
    std::vector<TableBuffers> table_bufs;
    std::vector<flock_union::UnionTableDevice> tables;
    flock_union::ZerocheckTablesDev zc_tabs;

    // Padding runs & intervals (cached on device once per circuit context)
    std::vector<flock_union::PaddingRunSpec> bool_padding_runs;
    std::vector<flock_union::PaddingRunSpec> union_padding_runs;
    flock_union::DevBuf<flock_union::PaddingRunDev> d_bool_padding_runs;
    uint32_t num_bool_padding_runs_dev = 0;

    // Wiring metadata (sigma/copy_classes stored on host; d_sigma_resident cached on >= 40 GiB GPUs)
    FlockWiringDesc wiring{};
    std::vector<FlockCellSlotDesc> cell_slots;
    std::vector<uint64_t> gkr_live_counts;
    std::vector<uint32_t> gkr_owner_slots;
    std::vector<uint32_t> gathered_slots;
    std::vector<uint32_t> public_col_slots;
    std::vector<uint32_t> host_sigma;
    std::vector<uint32_t> host_copy_class_ptr;
    std::vector<uint32_t> host_copy_class_cells;
    flock_union::DevBuf<uint32_t> d_sigma_resident;

    // PCS & grinding configs + precomputed linear tables
    FlockPcsConfig pcs{};
    FlockGrindingConfig grinding{};
    std::vector<F128> moore_inv;
    std::vector<F128> sqrt_basis;
};

extern "C" {

uint32_t flock_cuda_union_abi_version(void) {
    return FLOCK_UNION_ABI_VERSION;
}

int32_t flock_cuda_union_ctx_create(
    const FlockUnionCtxConfig* cfg,
    FlockUnionGpuContext** out_ctx,
    char* err_buf,
    uint32_t err_buf_len)
{
    if (!cfg || !out_ctx) {
        write_err(err_buf, err_buf_len, "null cfg or out_ctx pointer");
        return FLOCK_CUDA_ERR_NULL_PTR;
    }
    *out_ctx = nullptr;
    if (cfg->abi_version != FLOCK_UNION_ABI_VERSION) {
        write_err(err_buf, err_buf_len, "ABI version mismatch");
        return FLOCK_CUDA_ERR_ABI_MISMATCH;
    }
    if (cfg->num_tables == 0 || !cfg->tables || cfg->num_bool_padding_runs == 0 || !cfg->bool_padding_runs) {
        write_err(err_buf, err_buf_len, "invalid empty tables or padding runs");
        return FLOCK_CUDA_ERR_INVALID_ARG;
    }
    if (cfg->pcs.recursive_steps < 1 || cfg->pcs.m != cfg->dense_m) {
        write_err(err_buf, err_buf_len, "unsupported PCS recursive_steps or dense_m mismatch");
        return FLOCK_CUDA_ERR_UNSUPPORTED_CONFIG;
    }
    if (cfg->nu < 6 || cfg->m_bool < 13 || cfg->m_bool < cfg->nu + 7 || cfg->m_total < cfg->m_bool) {
        write_err(err_buf, err_buf_len, "invalid nu / m_bool / m_total (require nu >= 6, m_bool >= max(13, nu + 7), m_total >= m_bool)");
        return FLOCK_CUDA_ERR_UNSUPPORTED_CONFIG;
    }

    if (cfg->device_id >= 0) {
        cudaError_t se = cudaSetDevice(cfg->device_id);
        if (se != cudaSuccess) {
            write_err(err_buf, err_buf_len, cudaGetErrorString(se));
            return FLOCK_CUDA_ERR_CUDA;
        }
    }

    FlockUnionGpuContext* ctx = new (std::nothrow) FlockUnionGpuContext();
    if (!ctx) {
        write_err(err_buf, err_buf_len, "host OOM allocating FlockUnionGpuContext");
        return FLOCK_CUDA_ERR_OOM;
    }

    ctx->device_id = cfg->device_id;
    {
        size_t vfree = 0, vtot = 0;
        if (cudaMemGetInfo(&vfree, &vtot) == cudaSuccess) {
            ctx->vram_total = vtot;
        }
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess) {
            int smem_optin = 0;
            if (cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, cur_dev) == cudaSuccess &&
                smem_optin > 49152) {
                ctx->max_smem_optin = smem_optin;
            }
            int sms = 0;
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, cur_dev) == cudaSuccess && sms > 0) {
                ctx->sm_count = sms;
            }
            int l2 = 0;
            if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, cur_dev) == cudaSuccess && l2 > 0) {
                ctx->l2_bytes = l2;
            }
        }
    }
    ctx->alloc = fast_affine::FastAffineAlloc{&ctx->arena, arena_alloc_cb, arena_free_cb};
    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&ctx->copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->chunk_done[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->chunk_done[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->upload_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->pub_upload_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->pack_ready_ev, cudaEventDisableTiming) != cudaSuccess) {
        flock_cuda_union_ctx_free(ctx);
        write_err(err_buf, err_buf_len, "CUDA stream/event creation failed");
        return FLOCK_CUDA_ERR_CUDA;
    }
    int low_prio = 0, high_prio = 0;
    const bool has_stream_prio =
        (cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio) == cudaSuccess && high_prio < low_prio);
    for (int s = 0; s < FlockUnionGpuContext::PACK_STREAMS; ++s) {
        // Give the low-SM native stream (`pack_streams[4]`) high priority so short-grid
        // kernels overlap immediately alongside SM-saturating packers without tail overhang.
        cudaError_t se = (s == 4 && has_stream_prio)
            ? cudaStreamCreateWithPriority(&ctx->pack_streams[s], cudaStreamNonBlocking, high_prio)
            : cudaStreamCreateWithFlags(&ctx->pack_streams[s], cudaStreamNonBlocking);
        if (se != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx->smem_done_ev[s], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx->pack_done_ev[s], cudaEventDisableTiming) != cudaSuccess) {
            flock_cuda_union_ctx_free(ctx);
            write_err(err_buf, err_buf_len, "CUDA pack stream/event creation failed");
            return FLOCK_CUDA_ERR_CUDA;
        }
    }
    // Pre-configure max dynamic shared memory for GPU pack kernels ONCE here so stream launches
    // never stall on per-launch cudaFuncSetAttribute calls.
    if (ctx->max_smem_optin > 49152) {
        auto set_optin = [&](const void* fn) {
            cudaFuncAttributes attr{};
            if (cudaFuncGetAttributes(&attr, fn) == cudaSuccess) {
                int avail = ctx->max_smem_optin - (int)attr.sharedSizeBytes;
                if (avail > 49152) {
                    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, avail);
                }
            }
            cudaGetLastError();
        };
        auto set_optin_all = [&](auto sb_tag) {
            constexpr bool SB = decltype(sb_tag)::value;
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint32_t, false, false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint32_t, false, true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint32_t, true,  false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint32_t, true,  true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint16_t, false, false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint16_t, false, true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint16_t, true,  false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint16_t, true,  true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint8_t,  false, false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint8_t,  false, true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint8_t,  true,  false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_bitslice_warp_kernel<uint8_t,  true,  true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<1u, false, false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<1u, false, true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<1u, true,  false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<1u, true,  true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<2u, false, false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<2u, false, true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<2u, true,  false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<2u, true,  true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<4u, false, false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<4u, false, true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<4u, true,  false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<4u, true,  true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<8u, false, false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<8u, false, true,  SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<8u, true,  false, SB>));
            set_optin(reinterpret_cast<const void*>(flock_union::gpu_pack_coop_warp_kernel<8u, true,  true,  SB>));
        };
        set_optin_all(std::integral_constant<bool, false>{});
        set_optin_all(std::integral_constant<bool, true>{});
    }
    if (ctx->pow_state.init() != 0) {
        flock_cuda_union_ctx_free(ctx);
        write_err(err_buf, err_buf_len, "FastAffinePowState init failed");
        return FLOCK_CUDA_ERR_CUDA;
    }

    ctx->nu = cfg->nu;
    ctx->m_total = cfg->m_total;
    ctx->m_bool = cfg->m_bool;
    ctx->dense_m = cfg->dense_m;
    ctx->dense_words = cfg->dense_words;
    ctx->committed_words = cfg->committed_words;
    std::memcpy(ctx->registry_digest, cfg->registry_digest, 32);
    std::memcpy(ctx->circuit_digest, cfg->circuit_digest, 32);
    if (cfg->domain && cfg->domain_len > 0) {
        ctx->domain.assign(cfg->domain, cfg->domain + cfg->domain_len);
    }

    // Upload Zerocheck Round 1 tables
    if (int rc = ctx->zc_tabs.init(ctx->alloc, cfg->zc_mcol, cfg->zc_f8mul, ctx->stream)) {
        flock_cuda_union_ctx_free(ctx);
        write_err(err_buf, err_buf_len, "failed to initialize zerocheck Round 1 GPU tables");
        return rc;
    }

    // Upload per-table SparseBinaryMatrix CSRs (and optional CSCs)
    ctx->table_bufs.resize(cfg->num_tables);
    ctx->tables.resize(cfg->num_tables);
    for (uint32_t t = 0; t < cfg->num_tables; t++) {
        const auto& src = cfg->tables[t];
        auto& dst = ctx->tables[t];
        auto& tb = ctx->table_bufs[t];
        if (!src.a_row_ptr || !src.a_col_idx || !src.b_row_ptr || !src.b_col_idx) {
            flock_cuda_union_ctx_free(ctx);
            write_err(err_buf, err_buf_len, "null CSR pointer in FlockTableDesc");
            return FLOCK_CUDA_ERR_NULL_PTR;
        }
        dst.k_log = src.k_log;
        dst.useful_bits = src.useful_bits;
        dst.padded_word_start = src.slot_offset_bits >> 7;
        dst.n_t = src.n_t;
        dst.dense_word_start = src.dense_word_start;
        dst.used_cols = src.used_cols;
        dst.const_pin_col = src.const_pin_col;
        dst.slot_prefix = src.slot_prefix;
        dst.slot_prefix_bits = src.slot_prefix_bits;

        dst.a_num_rows = src.a_num_rows;
        dst.a_num_cols = src.a_num_cols;
        dst.a_nnz = src.a_nnz;
        if (tb.a_row_ptr.allocate(ctx->alloc, src.a_num_rows + 1) ||
            tb.a_col_idx.allocate(ctx->alloc, std::max<uint64_t>(1, src.a_nnz))) {
            flock_cuda_union_ctx_free(ctx);
            write_err(err_buf, err_buf_len, "GPU OOM allocating A CSR");
            return FLOCK_CUDA_ERR_OOM;
        }
        cudaMemcpyAsync(tb.a_row_ptr.ptr, src.a_row_ptr, (size_t)(src.a_num_rows + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
        if (src.a_nnz > 0) {
            cudaMemcpyAsync(tb.a_col_idx.ptr, src.a_col_idx, (size_t)src.a_nnz * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
        }
        dst.d_a_row_ptr = tb.a_row_ptr.ptr;
        dst.d_a_col_idx = tb.a_col_idx.ptr;
        if (src.a_csc_col_ptr && src.a_csc_row_idx) {
            if (tb.a_csc_col_ptr.allocate(ctx->alloc, src.a_num_cols + 1) ||
                tb.a_csc_row_idx.allocate(ctx->alloc, std::max<uint64_t>(1, src.a_nnz))) {
                flock_cuda_union_ctx_free(ctx);
                return FLOCK_CUDA_ERR_OOM;
            }
            cudaMemcpyAsync(tb.a_csc_col_ptr.ptr, src.a_csc_col_ptr, (size_t)(src.a_num_cols + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
            if (src.a_nnz > 0) cudaMemcpyAsync(tb.a_csc_row_idx.ptr, src.a_csc_row_idx, (size_t)src.a_nnz * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
            dst.d_a_csc_col_ptr = tb.a_csc_col_ptr.ptr;
            dst.d_a_csc_row_idx = tb.a_csc_row_idx.ptr;
        } else if (src.a_num_cols > 0) {
            std::vector<uint32_t> col_ptr(src.a_num_cols + 1u, 0u);
            for (uint32_t r = 0; r < src.a_num_rows; r++) {
                uint32_t p0 = src.a_row_ptr[r], p1 = src.a_row_ptr[r + 1u];
                for (uint32_t k = p0; k < p1; k++) {
                    uint32_t c = src.a_col_idx[k];
                    if (c < src.a_num_cols) col_ptr[c + 1u]++;
                }
            }
            for (uint32_t c = 0; c < src.a_num_cols; c++) col_ptr[c + 1u] += col_ptr[c];
            uint32_t csc_nnz = col_ptr[src.a_num_cols];
            std::vector<uint32_t> row_idx(csc_nnz, 0u);
            std::vector<uint32_t> cursor = col_ptr;
            for (uint32_t r = 0; r < src.a_num_rows; r++) {
                uint32_t p0 = src.a_row_ptr[r], p1 = src.a_row_ptr[r + 1u];
                for (uint32_t k = p0; k < p1; k++) {
                    uint32_t c = src.a_col_idx[k];
                    if (c < src.a_num_cols) row_idx[cursor[c]++] = r;
                }
            }
            if (tb.a_csc_col_ptr.allocate(ctx->alloc, src.a_num_cols + 1u) ||
                tb.a_csc_row_idx.allocate(ctx->alloc, std::max<uint64_t>(1, csc_nnz))) {
                flock_cuda_union_ctx_free(ctx);
                return FLOCK_CUDA_ERR_OOM;
            }
            cudaMemcpyAsync(tb.a_csc_col_ptr.ptr, col_ptr.data(), (size_t)(src.a_num_cols + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
            if (csc_nnz > 0) cudaMemcpyAsync(tb.a_csc_row_idx.ptr, row_idx.data(), (size_t)csc_nnz * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
            dst.d_a_csc_col_ptr = tb.a_csc_col_ptr.ptr;
            dst.d_a_csc_row_idx = tb.a_csc_row_idx.ptr;
        }

        dst.b_num_rows = src.b_num_rows;
        dst.b_num_cols = src.b_num_cols;
        dst.b_nnz = src.b_nnz;
        if (tb.b_row_ptr.allocate(ctx->alloc, src.b_num_rows + 1) ||
            tb.b_col_idx.allocate(ctx->alloc, std::max<uint64_t>(1, src.b_nnz))) {
            flock_cuda_union_ctx_free(ctx);
            write_err(err_buf, err_buf_len, "GPU OOM allocating B CSR");
            return FLOCK_CUDA_ERR_OOM;
        }
        cudaMemcpyAsync(tb.b_row_ptr.ptr, src.b_row_ptr, (size_t)(src.b_num_rows + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
        if (src.b_nnz > 0) {
            cudaMemcpyAsync(tb.b_col_idx.ptr, src.b_col_idx, (size_t)src.b_nnz * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
        }
        dst.d_b_row_ptr = tb.b_row_ptr.ptr;
        dst.d_b_col_idx = tb.b_col_idx.ptr;
        if (src.b_csc_col_ptr && src.b_csc_row_idx) {
            if (tb.b_csc_col_ptr.allocate(ctx->alloc, src.b_num_cols + 1) ||
                tb.b_csc_row_idx.allocate(ctx->alloc, std::max<uint64_t>(1, src.b_nnz))) {
                flock_cuda_union_ctx_free(ctx);
                return FLOCK_CUDA_ERR_OOM;
            }
            cudaMemcpyAsync(tb.b_csc_col_ptr.ptr, src.b_csc_col_ptr, (size_t)(src.b_num_cols + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
            if (src.b_nnz > 0) cudaMemcpyAsync(tb.b_csc_row_idx.ptr, src.b_csc_row_idx, (size_t)src.b_nnz * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
            dst.d_b_csc_col_ptr = tb.b_csc_col_ptr.ptr;
            dst.d_b_csc_row_idx = tb.b_csc_row_idx.ptr;
        } else if (src.b_num_cols > 0) {
            std::vector<uint32_t> col_ptr(src.b_num_cols + 1u, 0u);
            for (uint32_t r = 0; r < src.b_num_rows; r++) {
                uint32_t p0 = src.b_row_ptr[r], p1 = src.b_row_ptr[r + 1u];
                for (uint32_t k = p0; k < p1; k++) {
                    uint32_t c = src.b_col_idx[k];
                    if (c < src.b_num_cols) col_ptr[c + 1u]++;
                }
            }
            for (uint32_t c = 0; c < src.b_num_cols; c++) col_ptr[c + 1u] += col_ptr[c];
            uint32_t csc_nnz = col_ptr[src.b_num_cols];
            std::vector<uint32_t> row_idx(csc_nnz, 0u);
            std::vector<uint32_t> cursor = col_ptr;
            for (uint32_t r = 0; r < src.b_num_rows; r++) {
                uint32_t p0 = src.b_row_ptr[r], p1 = src.b_row_ptr[r + 1u];
                for (uint32_t k = p0; k < p1; k++) {
                    uint32_t c = src.b_col_idx[k];
                    if (c < src.b_num_cols) row_idx[cursor[c]++] = r;
                }
            }
            if (tb.b_csc_col_ptr.allocate(ctx->alloc, src.b_num_cols + 1u) ||
                tb.b_csc_row_idx.allocate(ctx->alloc, std::max<uint64_t>(1, csc_nnz))) {
                flock_cuda_union_ctx_free(ctx);
                return FLOCK_CUDA_ERR_OOM;
            }
            cudaMemcpyAsync(tb.b_csc_col_ptr.ptr, col_ptr.data(), (size_t)(src.b_num_cols + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
            if (csc_nnz > 0) cudaMemcpyAsync(tb.b_csc_row_idx.ptr, row_idx.data(), (size_t)csc_nnz * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
            dst.d_b_csc_col_ptr = tb.b_csc_col_ptr.ptr;
            dst.d_b_csc_row_idx = tb.b_csc_row_idx.ptr;
        }

        // Compile word-level shift-mask schedule for `(A_0 * z, B_0 * z)` so GPU zerocheck
        // loads each distinct input 64-bit half-word once per output column and scatters
        // all matching bit lanes via masked shift-XOR.
        if (src.used_cols > 0) {
            std::vector<uint32_t> h_col_group_ptr(src.used_cols + 1u, 0u);
            std::vector<flock_union::AbHalfGroup> h_groups;
            std::vector<flock_union::AbShiftOp> h_ops;
            h_groups.reserve(src.used_cols * 4u);
            h_ops.reserve(src.used_cols * 16u);

            for (uint32_t c = 0; c < src.used_cols; c++) {
                h_col_group_ptr[c] = (uint32_t)h_groups.size();
                // Map half_id -> ((dst_reg, shift) -> src_mask)
                std::map<uint32_t, std::map<std::pair<uint32_t, int32_t>, uint64_t>> by_half;
                uint32_t base_bit = c << 7;
                for (uint32_t b = 0; b < 128u; b++) {
                    uint32_t mrow = base_bit + b;
                    uint32_t dst_bit = b & 63u;
                    if (mrow < src.a_num_rows) {
                        uint32_t p0 = src.a_row_ptr[mrow];
                        uint32_t p1 = src.a_row_ptr[mrow + 1u];
                        uint32_t dst_reg = (b < 64u) ? 0u : 1u;
                        for (uint32_t k = p0; k < p1; k++) {
                            uint32_t col = src.a_col_idx[k];
                            if ((col >> 7) >= src.used_cols) continue;
                            uint32_t half_id = col >> 6;
                            uint32_t src_bit = col & 63u;
                            int32_t sh = (int32_t)dst_bit - (int32_t)src_bit;
                            by_half[half_id][{dst_reg, sh}] ^= (1ull << src_bit);
                        }
                    }
                    if (mrow < src.b_num_rows) {
                        uint32_t p0 = src.b_row_ptr[mrow];
                        uint32_t p1 = src.b_row_ptr[mrow + 1u];
                        uint32_t dst_reg = (b < 64u) ? 2u : 3u;
                        for (uint32_t k = p0; k < p1; k++) {
                            uint32_t col = src.b_col_idx[k];
                            if ((col >> 7) >= src.used_cols) continue;
                            uint32_t half_id = col >> 6;
                            uint32_t src_bit = col & 63u;
                            int32_t sh = (int32_t)dst_bit - (int32_t)src_bit;
                            by_half[half_id][{dst_reg, sh}] ^= (1ull << src_bit);
                        }
                    }
                }
                for (const auto& kv : by_half) {
                    uint32_t op_begin = (uint32_t)h_ops.size();
                    for (const auto& op_kv : kv.second) {
                        if (op_kv.second == 0ull) continue;
                        h_ops.push_back(flock_union::AbShiftOp{
                            op_kv.second,
                            op_kv.first.second,
                            op_kv.first.first
                        });
                    }
                    uint32_t op_end = (uint32_t)h_ops.size();
                    if (op_end > op_begin) {
                        h_groups.push_back(flock_union::AbHalfGroup{kv.first, op_begin, op_end, 0u});
                    }
                }
            }
            h_col_group_ptr[src.used_cols] = (uint32_t)h_groups.size();

            if (tb.ab_col_group_ptr.allocate(ctx->alloc, h_col_group_ptr.size()) ||
                tb.ab_groups.allocate(ctx->alloc, std::max<size_t>(1, h_groups.size())) ||
                tb.ab_ops.allocate(ctx->alloc, std::max<size_t>(1, h_ops.size()))) {
                flock_cuda_union_ctx_free(ctx);
                write_err(err_buf, err_buf_len, "GPU OOM allocating shift-mask AB schedule");
                return FLOCK_CUDA_ERR_OOM;
            }
            cudaMemcpyAsync(tb.ab_col_group_ptr.ptr, h_col_group_ptr.data(),
                            h_col_group_ptr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
            if (!h_groups.empty()) {
                cudaMemcpyAsync(tb.ab_groups.ptr, h_groups.data(),
                                h_groups.size() * sizeof(flock_union::AbHalfGroup), cudaMemcpyHostToDevice, ctx->stream);
            }
            if (!h_ops.empty()) {
                cudaMemcpyAsync(tb.ab_ops.ptr, h_ops.data(),
                                h_ops.size() * sizeof(flock_union::AbShiftOp), cudaMemcpyHostToDevice, ctx->stream);
            }
            dst.d_ab_col_group_ptr = tb.ab_col_group_ptr.ptr;
            dst.d_ab_groups = tb.ab_groups.ptr;
            dst.d_ab_ops = tb.ab_ops.ptr;
        }
    }

    // Reject rectangular_prefix_columns configurations: CPU open_batch_merged runs
    // block_first_phase + rho.rotate_left(k_cols - 1), whereas GPU open_merged_union.cuh
    // implements the general virtual 2-round sumcheck without block-first rotation.
    {
        uint32_t total_col_bits = ctx->m_total - 7u - ctx->nu;
        if (total_col_bits < 30u && ctx->nu < 63u) {
            std::vector<uint64_t> heights(1ull << total_col_bits, 0ull);
            for (const auto& tb : ctx->tables) {
                uint64_t col_off = tb.padded_word_start >> ctx->nu;
                for (uint32_t c = 0; c < tb.used_cols; c++) {
                    if (col_off + c < heights.size()) heights[col_off + c] = tb.n_t;
                }
            }
            if (heights.size() >= 2 && (heights.size() & (heights.size() - 1)) == 0) {
                uint64_t full = 1ull << ctx->nu;
                size_t p = 0;
                while (p < heights.size() && heights[p] == full) p++;
                bool tail_zero = true;
                for (size_t i = p; i < heights.size(); i++) {
                    if (heights[i] != 0ull) { tail_zero = false; break; }
                }
                if (p >= 1 && tail_zero) {
                    flock_cuda_union_ctx_free(ctx);
                    write_err(err_buf, err_buf_len, "rectangular_prefix_columns requires CPU fallback");
                    return FLOCK_CUDA_ERR_UNSUPPORTED_CONFIG;
                }
            }
        }
    }

    // Copy padding runs and upload compact device descriptors once.
    ctx->bool_padding_runs.resize(cfg->num_bool_padding_runs);
    for (uint32_t i = 0; i < cfg->num_bool_padding_runs; i++) {
        const auto& r = cfg->bool_padding_runs[i];
        ctx->bool_padding_runs[i] = flock_union::PaddingRunSpec{r.k_log, r.useful_bits_per_block, r.n_blocks};
    }
    {
        auto h_pruns = flock_union::build_padding_runs_dev_host(ctx->bool_padding_runs);
        ctx->num_bool_padding_runs_dev = (uint32_t)h_pruns.size();
        if (!h_pruns.empty()) {
            if (ctx->d_bool_padding_runs.allocate(ctx->alloc, h_pruns.size())) {
                flock_cuda_union_ctx_free(ctx);
                write_err(err_buf, err_buf_len, "GPU OOM allocating d_bool_padding_runs");
                return FLOCK_CUDA_ERR_OOM;
            }
            if (cudaMemcpyAsync(ctx->d_bool_padding_runs.ptr, h_pruns.data(),
                                h_pruns.size() * sizeof(flock_union::PaddingRunDev),
                                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                flock_cuda_union_ctx_free(ctx);
                write_err(err_buf, err_buf_len, "cudaMemcpyAsync failed for d_bool_padding_runs");
                return FLOCK_CUDA_ERR_CUDA;
            }
        }
    }
    if (cfg->union_padding_runs && cfg->num_union_padding_runs > 0) {
        ctx->union_padding_runs.resize(cfg->num_union_padding_runs);
        for (uint32_t i = 0; i < cfg->num_union_padding_runs; i++) {
            const auto& r = cfg->union_padding_runs[i];
            ctx->union_padding_runs[i] = flock_union::PaddingRunSpec{r.k_log, r.useful_bits_per_block, r.n_blocks};
        }
    }

    // Copy wiring descriptors to host vectors
    const auto& w = cfg->wiring;
    if (w.num_cell_slots < 2 || !w.cell_slots || !w.gkr_live_counts || !w.gkr_owner_slots) {
        flock_cuda_union_ctx_free(ctx);
        write_err(err_buf, err_buf_len, "invalid wiring descriptors");
        return FLOCK_CUDA_ERR_INVALID_ARG;
    }
    if (!w.sigma && (!w.copy_class_ptr || !w.copy_class_cells)) {
        flock_cuda_union_ctx_free(ctx);
        write_err(err_buf, err_buf_len, "wiring requires sigma or copy_classes");
        return FLOCK_CUDA_ERR_INVALID_ARG;
    }
    ctx->wiring = w;
    ctx->cell_slots.assign(w.cell_slots, w.cell_slots + w.num_cell_slots);
    ctx->gkr_live_counts.assign(w.gkr_live_counts, w.gkr_live_counts + w.num_cell_slots);
    ctx->gkr_owner_slots.assign(w.gkr_owner_slots, w.gkr_owner_slots + w.num_cell_slots);
    ctx->wiring.cell_slots = ctx->cell_slots.data();
    ctx->wiring.gkr_live_counts = ctx->gkr_live_counts.data();
    ctx->wiring.gkr_owner_slots = ctx->gkr_owner_slots.data();

    if (w.num_gathered_slots > 0 && w.gathered_slots) {
        ctx->gathered_slots.assign(w.gathered_slots, w.gathered_slots + w.num_gathered_slots);
        ctx->wiring.gathered_slots = ctx->gathered_slots.data();
    } else {
        ctx->wiring.gathered_slots = nullptr;
    }
    if (w.num_public_col_slots > 0 && w.public_col_slots) {
        ctx->public_col_slots.assign(w.public_col_slots, w.public_col_slots + w.num_public_col_slots);
        ctx->wiring.public_col_slots = ctx->public_col_slots.data();
    } else {
        ctx->wiring.public_col_slots = nullptr;
    }

    if (w.sigma && w.sigma_len > 0) {
        ctx->host_sigma.assign(w.sigma, w.sigma + w.sigma_len);
        ctx->wiring.sigma = ctx->host_sigma.data();
    } else {
        ctx->wiring.sigma = nullptr;
    }
    if (w.copy_class_ptr && w.copy_class_cells) {
        ctx->host_copy_class_ptr.assign(w.copy_class_ptr, w.copy_class_ptr + w.num_copy_classes + 1);
        ctx->host_copy_class_cells.assign(w.copy_class_cells, w.copy_class_cells + w.num_wired_cells);
        ctx->wiring.copy_class_ptr = ctx->host_copy_class_ptr.data();
        ctx->wiring.copy_class_cells = ctx->host_copy_class_cells.data();
    } else {
        ctx->wiring.copy_class_ptr = nullptr;
        ctx->wiring.copy_class_cells = nullptr;
    }

    ctx->pcs = cfg->pcs;
    ctx->grinding = cfg->grinding;
    ctx->moore_inv = flock_union::compute_moore_inverse_hd();
    ctx->sqrt_basis = flock_union::compute_sqrt_basis_hd();

    // On large-VRAM GPUs (>= 40 GiB, e.g. RTX PRO 6000 96 GiB), build and cache `d_sigma`
    // persistently on device once so Phase 3 skips per-prove sigma upload/reconstruction.
    if (ctx->vram_total >= (40ull << 30) && ctx->wiring.mu <= 31u) {
        uint64_t n_cells = 1ull << ctx->wiring.mu;
        if (ctx->d_sigma_resident.allocate(ctx->alloc, n_cells) == 0) {
            if (ctx->wiring.sigma && ctx->wiring.sigma_len == n_cells) {
                cudaMemcpyAsync(ctx->d_sigma_resident.ptr, ctx->wiring.sigma,
                                n_cells * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
            } else if (ctx->wiring.copy_class_ptr && ctx->wiring.copy_class_cells) {
                unsigned g_init = (unsigned)std::min<uint64_t>((n_cells + 255ull) / 256ull, 4096ull);
                flock_union::gkr_init_sigma_identity_kernel<0><<<g_init, 256, 0, ctx->stream>>>(
                    ctx->d_sigma_resident.ptr, n_cells);

                uint32_t ng = ctx->wiring.num_cell_slots;
                std::vector<uint32_t> h_iota_to_gkr(ng);
                bool need_remap = false;
                for (uint32_t i = 0; i < ng; i++) {
                    h_iota_to_gkr[i] = ctx->wiring.cell_slots[i].gkr_slot;
                    if (h_iota_to_gkr[i] != i) need_remap = true;
                }
                flock_union::DevBuf<uint32_t> d_ptr(ctx->alloc), d_cells(ctx->alloc), d_remap(ctx->alloc);
                if (d_ptr.allocate(ctx->alloc, ctx->wiring.num_copy_classes + 1) == 0 &&
                    d_cells.allocate(ctx->alloc, ctx->wiring.num_wired_cells) == 0 &&
                    (!need_remap || d_remap.allocate(ctx->alloc, ng) == 0)) {
                    cudaMemcpyAsync(d_ptr.ptr, ctx->wiring.copy_class_ptr,
                                    (ctx->wiring.num_copy_classes + 1) * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, ctx->stream);
                    cudaMemcpyAsync(d_cells.ptr, ctx->wiring.copy_class_cells,
                                    ctx->wiring.num_wired_cells * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, ctx->stream);
                    if (need_remap) {
                        cudaMemcpyAsync(d_remap.ptr, h_iota_to_gkr.data(),
                                        ng * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream);
                    }
                    unsigned g_cc = (ctx->wiring.num_copy_classes + 255u) / 256u;
                    if (g_cc > 0) {
                        flock_union::gkr_apply_copy_classes_kernel<0><<<g_cc, 256, 0, ctx->stream>>>(
                            d_ptr.ptr, d_cells.ptr, ctx->wiring.num_copy_classes,
                            need_remap ? d_remap.ptr : nullptr, ctx->nu, ctx->d_sigma_resident.ptr);
                    }
                    cudaStreamSynchronize(ctx->stream);
                } else {
                    ctx->d_sigma_resident.reset();
    ctx->d_bool_padding_runs.reset();
    ctx->num_bool_padding_runs_dev = 0;
                }
            } else {
                ctx->d_sigma_resident.reset();
    ctx->d_bool_padding_runs.reset();
    ctx->num_bool_padding_runs_dev = 0;
            }
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        flock_cuda_union_ctx_free(ctx);
        write_err(err_buf, err_buf_len, "CUDA synchronize failed during ctx_create");
        return FLOCK_CUDA_ERR_CUDA;
    }

    ctx->arena.persistent_bytes = ctx->arena.live_bytes;
    *out_ctx = ctx;
    return FLOCK_CUDA_OK;
}

void flock_cuda_union_ctx_free(FlockUnionGpuContext* ctx) {
    if (!ctx) return;
    ctx->pack_progs.clear();
    ctx->pack_prog_bufs.clear();
    ctx->d_b3_in.reset();
    ctx->d_b3_in_cap = 0;
    if (ctx->h_pinned_b3) {
        cudaFreeHost(ctx->h_pinned_b3);
        ctx->h_pinned_b3 = nullptr;
        ctx->pinned_b3_cap = 0;
    }
    ctx->d_keccak_in.reset();
    ctx->d_keccak_in_cap = 0;
    if (ctx->h_pinned_keccak) {
        cudaFreeHost(ctx->h_pinned_keccak);
        ctx->h_pinned_keccak = nullptr;
        ctx->pinned_keccak_cap = 0;
    }
    ctx->fp64_mul_buf.free_all();
    ctx->fp64_mul2_buf.free_all();
    ctx->fp64_ext2_mul_buf.free_all();
    ctx->fp64_sd_rows_buf.free_all();
    ctx->fp64_sd_chunks_buf.free_all();
    ctx->fp64_e2sd_rows_buf.free_all();
    ctx->fp64_e2sd_wchunks_buf.free_all();
    ctx->fp64_e2sd_xchunks_buf.free_all();
    if (ctx->h_pinned_public) {
        cudaFreeHost(ctx->h_pinned_public);
        ctx->h_pinned_public = nullptr;
        ctx->pinned_public_cap = 0;
    }
    if (ctx->h_pinned_pack) {
        cudaFreeHost(ctx->h_pinned_pack);
        ctx->h_pinned_pack = nullptr;
    }
    ctx->d_sigma_resident.reset();
    ctx->d_bool_padding_runs.reset();
    ctx->num_bool_padding_runs_dev = 0;
    ctx->zc_tabs.d_t0.reset();
    ctx->zc_tabs.d_f8mul.reset();
    ctx->zc_tabs.d_phi.reset();
    ctx->zc_tabs.d_convert.reset();
    ctx->table_bufs.clear();
    ctx->pow_state.free();
    ctx->arena.destroy_all();
    for (int i = 0; i < 2; i++) {
        if (ctx->h_pinned_q[i]) cudaFreeHost(ctx->h_pinned_q[i]);
        if (ctx->chunk_done[i]) cudaEventDestroy(ctx->chunk_done[i]);
    }
    for (int s = 0; s < FlockUnionGpuContext::PACK_STREAMS; ++s) {
        if (ctx->smem_done_ev[s]) cudaEventDestroy(ctx->smem_done_ev[s]);
        if (ctx->pack_done_ev[s]) cudaEventDestroy(ctx->pack_done_ev[s]);
        if (ctx->pack_streams[s]) cudaStreamDestroy(ctx->pack_streams[s]);
    }
    if (ctx->pack_ready_ev) cudaEventDestroy(ctx->pack_ready_ev);
    if (ctx->pub_upload_done) cudaEventDestroy(ctx->pub_upload_done);
    if (ctx->upload_done) cudaEventDestroy(ctx->upload_done);
    if (ctx->copy_stream) cudaStreamDestroy(ctx->copy_stream);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

// Shared Phases 1..5 proving pipeline after `d_q` is populated on device.
static int32_t prove_union_with_d_q(
    FlockUnionGpuContext* ctx,
    flock_union::DevBuf<F128>& d_q,
    uint64_t q_len,
    const FlockF128* public_words,
    uint64_t num_public_words,
    std::chrono::steady_clock::time_point t_total_start,
    FlockUnionProofOutput* out,
    flock_union::DevBuf<F128>* d_a_pre = nullptr,
    flock_union::DevBuf<F128>* d_b_pre = nullptr,
    uint64_t pre_full_len = 0,
    const uint8_t* pre_full_ready = nullptr,
    flock_union::DevBuf<F128>* d_host_a_all = nullptr,
    flock_union::DevBuf<F128>* d_host_b_all = nullptr,
    const F128* const* d_a_table_pre = nullptr,
    const F128* const* d_b_table_pre = nullptr,
    AsyncPublicsDigest* pub_dig_task = nullptr)
{
    auto fail_with = [&](int32_t code, const char* msg) -> int32_t {
        cudaError_t le = cudaGetLastError();
        out->cuda_error = (int32_t)le;
        out->peak_vram_bytes = ctx->arena.get_peak_bytes();
        write_err(out->error_msg, FLOCK_ERR_MSG_LEN, msg);
        return code;
    };

    uint32_t k0 = ctx->pcs.initial_k;
    uint32_t c0 = ctx->pcs.initial_log_msg_cols;
    uint32_t num_lanes = (ctx->pcs.num_lanes == 0) ? (1u << k0) : ctx->pcs.num_lanes;

    if (num_public_words > 0 && !public_words) {
        return fail_with(FLOCK_CUDA_ERR_NULL_PTR, "public_words is NULL");
    }

    AsyncPublicsDigest local_pub_dig;
    if (!pub_dig_task) {
        local_pub_dig.start(public_words, num_public_words);
        pub_dig_task = &local_pub_dig;
    }

    flock_union::DevBuf<F128> d_public(ctx->alloc);
    // RAII guard ensures any async H2D on copy_stream completes before `d_public` frees on error paths.
    struct CopyEventSyncGuard {
        cudaEvent_t ev = nullptr;
        bool armed = false;
        ~CopyEventSyncGuard() {
            if (armed && ev) {
                cudaEventSynchronize(ev);
            }
        }
    } pub_copy_guard{ctx->pub_upload_done, false};

    if (num_public_words > 0) {
        if (int rc = d_public.allocate(ctx->alloc, num_public_words)) {
            return fail_with(rc, "GPU OOM allocating d_public");
        }
        // Upload public_words asynchronously on copy_stream overlapped with L0 commit + ZC/LC.
        if (cudaMemcpyAsync(d_public.ptr, public_words, (size_t)num_public_words * sizeof(F128),
                            cudaMemcpyHostToDevice, ctx->copy_stream) != cudaSuccess ||
            cudaEventRecord(ctx->pub_upload_done, ctx->copy_stream) != cudaSuccess) {
            cudaStreamSynchronize(ctx->copy_stream);
            return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading public_words");
        }
        pub_copy_guard.armed = true;
    }

    // ---- Phase 1: L0 Streaming Commit --------------------------------------
    auto t1_start = std::chrono::steady_clock::now();
    uint32_t blk_log_0 = c0 + ctx->pcs.log_inv_rates[0];
    std::vector<uint32_t> strat0;
    if (ctx->pcs.stratified[0].num_summands > 0 && ctx->pcs.stratified[0].log_block_len == blk_log_0) {
        strat0.assign(ctx->pcs.stratified[0].summand_depths,
                      ctx->pcs.stratified[0].summand_depths + ctx->pcs.stratified[0].num_summands);
    } else {
        strat0 = fast_affine::level_schedule_decompose(ctx->pcs.queries[0], blk_log_0);
    }
    uint32_t cap_depth_0 = blake3_ch::stratified_cap_depth(strat0);
    uint64_t l0_num_leaves = 1ull << blk_log_0;
    uint64_t l0_tree_nodes = 2ull * l0_num_leaves - 1ull;

    flock_union::DevBuf<uint8_t> d_l0_tree(ctx->alloc);
    if (int rc = d_l0_tree.allocate(ctx->alloc, l0_tree_nodes * 32ull)) {
        return fail_with(rc, "GPU OOM allocating d_l0_tree");
    }
    fast_affine::FastAffineL0CommitResult commit_res;
    uint64_t lane_words_c0 = 1ull << c0;
    int live_lanes_hint = (q_len > 0)
        ? (int)std::min<uint64_t>((q_len + lane_words_c0 - 1ull) >> c0, (uint64_t)num_lanes)
        : 0;

    // Runtime VRAM-adaptive L0 codeword retention:
    // Retain the encoded lane-major L0 codeword across Phases 2..4 when free VRAM
    // (including cached arena blocks) exceeds `codeword_bytes + safety_margin`,
    // avoiding pruned-NTT query recomputation in Phase 4. Tighter-VRAM GPUs
    // automatically use the streaming pruned-NTT GPU path without OOM risk.
    flock_union::DevBuf<F128> d_l0_codeword(ctx->alloc);
    bool retain_l0_cw = false;
    if (live_lanes_hint > 0) {
        const char* force_stream_env = std::getenv("FLOCK_PCS_STREAM_L0_CW");
        bool force_stream = (force_stream_env && force_stream_env[0] == '1');
        size_t vram_free = 0, vram_total = 0;
        if (!force_stream && cudaMemGetInfo(&vram_free, &vram_total) == cudaSuccess) {
            const uint64_t l0_cw_elems = (uint64_t)live_lanes_hint * l0_num_leaves;
            const size_t l0_cw_bytes = (size_t)l0_cw_elems * sizeof(F128);

            uint64_t gkr_live_sum = 0ull;
            for (uint64_t c : ctx->gkr_live_counts) gkr_live_sum += c;
            const size_t q_bytes = (size_t)q_len * sizeof(F128);
            const size_t phase2_need = (d_a_pre != nullptr)
                ? (q_bytes + (512ull << 20))
                : (3ull * q_bytes + (512ull << 20));
            const size_t sigma_need = (ctx->d_sigma_resident.ptr != nullptr || ctx->wiring.mu > 31u)
                ? 0ull
                : ((size_t)(1ull << ctx->wiring.mu) * sizeof(uint32_t));
            const size_t phase3_need = (size_t)gkr_live_sum * 4ull * sizeof(F128) + sigma_need + (1ull << 30);
            const size_t phase4_need = 3ull * q_bytes + (1ull << 30);
            const size_t safety_margin = std::max<size_t>(
                std::max<size_t>(phase2_need, phase3_need),
                std::max<size_t>(phase4_need, (4ull << 30)));
            const size_t avail_vram = vram_free + ctx->arena.free_cache_bytes();

            if (avail_vram >= l0_cw_bytes && (avail_vram - l0_cw_bytes) >= safety_margin) {
                if (d_l0_codeword.allocate(ctx->alloc, l0_cw_elems) == 0) {
                    retain_l0_cw = true;
                }
            }
        }
    }

    if (int rc = fast_affine::commit_lane_major_streaming(
            d_q.ptr, c0, ctx->pcs.log_inv_rates[0], num_lanes, cap_depth_0,
            d_l0_tree.ptr, commit_res, ctx->alloc, ctx->stream, true, live_lanes_hint,
            retain_l0_cw ? d_l0_codeword.ptr : nullptr)) {
        return fail_with(rc, "commit_lane_major_streaming failed");
    }
    auto t1_end = std::chrono::steady_clock::now();
    out->commit_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1_end - t1_start).count();

    // ---- Statement Binding (flock-mixed-v1 + flock-circuit-stmt-v2) --------
    Blake3Challenger challenger(ctx->domain.data(), ctx->domain.size());
    challenger.observe_label("flock-mixed-v1");
    challenger.observe_bytes(ctx->registry_digest, 32);
    {
        std::vector<uint8_t> counts_le(ctx->tables.size() * 8ull);
        for (size_t i = 0; i < ctx->tables.size(); i++) {
            blake3_ch::le64(counts_le.data() + i * 8ull, ctx->tables[i].n_t);
        }
        challenger.observe_bytes(counts_le.data(), counts_le.size());
    }
    challenger.observe_bytes(commit_res.initial_cap.data(), commit_res.initial_cap.size());
    challenger.observe_label("flock-circuit-stmt-v2");
    challenger.observe_bytes(ctx->circuit_digest, 32);
    {
        uint8_t pub_dig[32];
        pub_dig_task->finish(pub_dig);
        challenger.observe_bytes(pub_dig, 32);
    }

    // Fork wiring challenger BEFORE Boolean zerocheck (must match Rust transcript order!)
    Blake3Challenger ch_w = challenger.fork("flock-par-wiring-v1");

    // ---- Phase 2: Boolean Zerocheck + Lincheck -----------------------------
    auto t2_start = std::chrono::steady_clock::now();
    flock_union::ZerocheckProofOut zc_proof;
    flock_union::ZerocheckClaimOut zc_claim;
    std::vector<F128> s_hat_v_c;
    auto zc_grinding = flock_union::ZcGrindingSchedule::from_cfg(ctx->grinding, ctx->m_bool);
    if (int rc = flock_union::prove_zerocheck_union_gpu(
            d_q.ptr, ctx->tables, ctx->bool_padding_runs, ctx->nu, ctx->m_bool,
            ctx->zc_tabs, zc_grinding, challenger, zc_proof, zc_claim, s_hat_v_c,
            ctx->alloc, &ctx->pow_state, ctx->stream,
            d_a_pre ? d_a_pre->ptr : nullptr,
            d_b_pre ? d_b_pre->ptr : nullptr,
            pre_full_len,
            pre_full_ready,
            d_a_table_pre,
            d_b_table_pre,
            d_a_pre ? d_a_pre : d_host_a_all,
            d_b_pre ? d_b_pre : d_host_b_all,
            ctx->d_bool_padding_runs.ptr,
            ctx->num_bool_padding_runs_dev)) {
        return fail_with(rc, "prove_zerocheck_union_gpu failed");
    }
    if (d_a_pre) d_a_pre->reset();
    if (d_b_pre) d_b_pre->reset();
    if (d_host_a_all) d_host_a_all->reset();
    if (d_host_b_all) d_host_b_all->reset();
    if (ctx->vram_total < (40ull << 30)) {
        ctx->arena.release_transient_cache();
    }
    auto t2_zc_end = std::chrono::steady_clock::now();
    out->zerocheck_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t2_zc_end - t2_start).count();

    uint32_t bool_col_log = ctx->m_bool - 7u - ctx->nu;
    std::vector<F128> x_inner_rest_ab;
    x_inner_rest_ab.reserve(1u + bool_col_log);
    x_inner_rest_ab.push_back(zc_claim.a_point_mlv[0]);
    for (uint32_t j = 0; j < bool_col_log; j++) {
        x_inner_rest_ab.push_back(zc_claim.a_point_mlv[1u + ctx->nu + j]);
    }
    std::vector<F128> x_outer_ab(zc_claim.a_point_mlv.begin() + 1, zc_claim.a_point_mlv.begin() + 1 + ctx->nu);

    flock_union::LincheckProofOut lc_proof;
    flock_union::LincheckClaimOut lc_claim;
    std::vector<F128> z_vec_pre, s_hat_v_ab;
    auto lc_grinding = flock_union::LcGrindingSchedule::from_cfg(ctx->grinding, 6u);
    if (int rc = flock_union::prove_lincheck_union_gpu(
            d_q.ptr, ctx->tables, ctx->nu, ctx->m_bool, zc_claim.z_skip,
            x_inner_rest_ab.data(), x_outer_ab.data(), lc_grinding, challenger,
            lc_proof, lc_claim, z_vec_pre, s_hat_v_ab,
            ctx->alloc, &ctx->pow_state, ctx->stream)) {
        return fail_with(rc, "prove_lincheck_union_gpu failed");
    }
    auto t2_lc_end = std::chrono::steady_clock::now();
    out->lincheck_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t2_lc_end - t2_zc_end).count();
    if (ctx->vram_total < (40ull << 30)) {
        ctx->arena.release_transient_cache();
    }

    // ---- Phase 3: Sequential Wiring Product-GKR ----------------------------
    auto t3_start = std::chrono::steady_clock::now();
    if (pub_copy_guard.armed) {
        if (cudaStreamWaitEvent(ctx->stream, ctx->pub_upload_done, 0) != cudaSuccess) {
            return fail_with(FLOCK_CUDA_ERR_CUDA, "failed waiting on pub_upload_done before wiring");
        }
    }
    uint32_t total_col_bits = ctx->m_total - 7u - ctx->nu;
    flock_union::WiringProofOut wiring_proof;
    std::vector<flock_union::PackedDirectClaimOut> packed_direct;
    auto gkr_grinding = flock_union::GkrGrindingSchedule::from_cfg(ctx->grinding);
    if (int rc = flock_union::prove_wiring_union_gpu(
            d_q.ptr, d_public.ptr, ctx->wiring, ctx->nu, total_col_bits,
            gkr_grinding, ch_w, wiring_proof, packed_direct,
            ctx->alloc, &ctx->pow_state, ctx->stream,
            ctx->d_sigma_resident.ptr)) {
        return fail_with(rc, "prove_wiring_union_gpu failed");
    }
    if (pub_copy_guard.armed) {
        cudaEventSynchronize(ctx->pub_upload_done);
        pub_copy_guard.armed = false;
    }
    d_public.reset(); // public words no longer needed on device
    if (ctx->vram_total < (40ull << 30)) {
        ctx->arena.release_transient_cache();
    }
    challenger.merge_child(ch_w);
    auto t3_end = std::chrono::steady_clock::now();
    out->wiring_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t3_end - t3_start).count();

    // ---- Phase 4: Merged Opening + Multipoint + L1..L4 Affine PCS ----------
    auto t4_start = std::chrono::steady_clock::now();
    std::vector<uint64_t> heights(1ull << total_col_bits, 0ull);
    for (const auto& tb : ctx->tables) {
        uint64_t col_off = tb.padded_word_start >> ctx->nu;
        for (uint32_t c = 0; c < tb.used_cols; c++) {
            if (col_off + c < heights.size()) heights[col_off + c] = tb.n_t;
        }
    }

    uint32_t frozen_high = ctx->m_total - ctx->m_bool;
    std::vector<F128> x_ab_full;
    x_ab_full.reserve(ctx->m_total - 6u);
    x_ab_full.push_back(lc_claim.r_inner_rest[0]); // dim6
    for (uint32_t j = 0; j < ctx->nu; j++) x_ab_full.push_back(x_outer_ab[j]);
    for (size_t j = 1; j < lc_claim.r_inner_rest.size(); j++) x_ab_full.push_back(lc_claim.r_inner_rest[j]);
    for (uint32_t j = 0; j < frozen_high; j++) x_ab_full.push_back(F128{0, 0});

    std::vector<F128> x_c_full;
    x_c_full.reserve(ctx->m_total - 6u);
    for (uint32_t j = 6u; j < ctx->m_bool; j++) x_c_full.push_back(zc_claim.r_init[j]);
    for (uint32_t j = 0; j < frozen_high; j++) x_c_full.push_back(F128{0, 0});

    std::vector<std::vector<F128>> x_outers = {std::move(x_ab_full), std::move(x_c_full)};
    std::vector<std::vector<F128>> pre_shat = {std::move(s_hat_v_ab), std::move(s_hat_v_c)};

    flock_union::MergedOpenProofOut merged_open_proof;
    auto open_grinding = flock_union::OpenGrindingSchedule::from_cfg(ctx->grinding);
    if (int rc = flock_union::prove_open_batch_merged_union_gpu(
            ctx->pcs, d_q.ptr, d_l0_tree.ptr, q_len, ctx->nu, heights,
            x_outers, pre_shat, packed_direct, ctx->moore_inv, ctx->sqrt_basis,
            open_grinding, challenger, merged_open_proof,
            ctx->alloc, &ctx->pow_state, ctx->stream,
            retain_l0_cw ? d_l0_codeword.ptr : nullptr,
            retain_l0_cw,
            retain_l0_cw ? commit_res.live_lanes : 0u)) {
        return fail_with(rc, "prove_open_batch_merged_union_gpu failed");
    }
    d_l0_codeword.reset();
    d_q.reset();
    d_l0_tree.reset();
    if (ctx->vram_total < (40ull << 30)) {
        ctx->arena.release_transient_cache();
    }

    auto t4_end = std::chrono::steady_clock::now();
    out->merged_open_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t4_end - t4_start).count();

    // ---- 5. Bincode v1 Serialization: (R1csProofCircuitMerged, Commitment) -
    std::vector<uint8_t> bytes;
    bytes.reserve(1024ull * 1024ull);
    BincodeWriter W{bytes};
    W.u8(1u); // boolean = Some(...)
    W.write_zerocheck(zc_proof);
    W.write_lincheck(lc_proof);
    W.u8(0u); // element = None
    W.write_wiring(wiring_proof);
    W.write_merged_open(merged_open_proof);

    uint64_t proof_prefix_len = (uint64_t)bytes.size();
    fast_affine::serialize_pcs_commitment(ctx->pcs, commit_res.initial_cap, bytes);

    out->data = reinterpret_cast<uint8_t*>(std::malloc(bytes.size()));
    if (!out->data) {
        return fail_with(FLOCK_CUDA_ERR_OOM, "host OOM allocating serialized proof output");
    }
    std::memcpy(out->data, bytes.data(), bytes.size());
    out->len = (uint64_t)bytes.size();
    out->proof_byte_len = proof_prefix_len;
    out->peak_vram_bytes = ctx->arena.get_peak_bytes();
    out->cuda_error = 0;

    auto t_total_end = std::chrono::steady_clock::now();
    out->total_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t_total_end - t_total_start).count();

    return FLOCK_CUDA_OK;
}

int32_t flock_cuda_union_ctx_register_pack_programs(
    FlockUnionGpuContext* ctx,
    uint32_t num_programs,
    const FlockPackProgramDesc* programs,
    char* err_buf,
    uint32_t err_buf_len)
{
    if (!ctx || (num_programs > 0 && !programs)) {
        write_err(err_buf, err_buf_len, "null ctx or programs pointer");
        return FLOCK_CUDA_ERR_NULL_PTR;
    }
    if (ctx->device_id >= 0) {
        cudaError_t se = cudaSetDevice(ctx->device_id);
        if (se != cudaSuccess) {
            write_err(err_buf, err_buf_len, cudaGetErrorString(se));
            return FLOCK_CUDA_ERR_CUDA;
        }
    }
    ctx->pack_progs.clear();
    ctx->pack_prog_bufs.clear();
    ctx->pack_progs.resize(num_programs);
    ctx->pack_prog_bufs.resize(num_programs);

    std::vector<std::vector<flock_union::PackedGate16>> h_packed_all(num_programs);
    std::vector<std::vector<uint16_t>> h_sources_all(num_programs);
    std::vector<std::vector<uint16_t>> h_in_to_reg_all(num_programs);
    std::vector<std::vector<flock_union::GpuPackSubblockDesc>> h_subblocks_all(num_programs);
    std::vector<std::vector<uint16_t>> h_sb_in_words_all(num_programs);
    std::vector<std::vector<uint16_t>> h_sb_in_map_all(num_programs);
    std::vector<std::vector<uint32_t>> h_zero_quarters_all(num_programs);
    for (uint32_t t = 0; t < num_programs; ++t) {
        const auto& p = programs[t];
        auto& dev = ctx->pack_progs[t];
        auto& bufs = ctx->pack_prog_bufs[t];
        dev = flock_union::GpuPackProgramDev{};
        dev.dense_word_start = p.dense_word_start;
        dev.n_t = p.n_t;
        dev.real_used_words = p.real_used_words;
        dev.gates_len = p.gates_len;
        dev.sources_len = p.sources_len;
        dev.num_regs = p.num_regs;
        dev.input_u32s = p.input_u32s;
        dev.enabled = false;
        if (p.gates_len == 0 || p.n_t == 0 || p.real_used_words == 0 || !p.gates || p.num_regs == 0) {
            continue;
        }
        auto& h_packed = h_packed_all[t];
        h_packed.resize(p.gates_len);
        uint32_t cur = 0u;
        for (uint32_t i = 0u; i < p.gates_len; ++i) {
            const FlockPackGate& g = p.gates[i];
            flock_union::PackedGate16 pg{};
            pg.tag_lens = (uint32_t)g.tag | ((uint32_t)g.len0 << 8) | ((uint32_t)g.len1 << 16);
            pg.expr_dsts = (uint32_t)g.expr0_dst | ((uint32_t)g.expr1_dst << 16);
            pg.gate_dst = (uint32_t)g.gate_dst;
            pg.src_off = cur;
            if (g.tag == flock_union::GPACK_TAG_LINEAR || g.tag == flock_union::GPACK_TAG_ZERO) {
                cur += (uint32_t)g.len0;
            } else if (g.tag == flock_union::GPACK_TAG_PRODUCT) {
                cur += (uint32_t)g.len0 + (uint32_t)g.len1;
            }
            h_packed[i] = pg;
        }
        if (cur > p.sources_len) {
            ctx->pack_progs.clear();
            ctx->pack_prog_bufs.clear();
            write_err(err_buf, err_buf_len, "pack program source cursor exceeds sources_len");
            return FLOCK_CUDA_ERR_INVALID_ARG;
        }
        if (p.sources_len > 0 && !p.sources) {
            ctx->pack_progs.clear();
            ctx->pack_prog_bufs.clear();
            write_err(err_buf, err_buf_len, "null pack program sources");
            return FLOCK_CUDA_ERR_NULL_PTR;
        }

        // First try exact static-liveness subblock partitioning with per-subblock local
        // frequency-sorted register compaction and sparse live-in input tables.
        const uint16_t* src_upload_ptr = p.sources;
        flock_union::GpuPackSubblockBuild sb_build = flock_union::build_gpu_pack_subblocks(
            p.gates, p.gates_len, p.sources, p.sources_len,
            p.num_regs, p.input_u32s, p.n_t, p.real_used_words, ctx->sm_count);
        if (sb_build.use_subblocks) {
            h_packed = std::move(sb_build.packed_gates);
            if (p.sources_len > 0u) {
                h_sources_all[t] = std::move(sb_build.remapped_sources);
                src_upload_ptr = h_sources_all[t].data();
            }
            h_subblocks_all[t] = std::move(sb_build.subblocks);
            h_sb_in_words_all[t] = std::move(sb_build.sb_in_words);
            h_sb_in_map_all[t] = std::move(sb_build.sb_in_map);
            h_zero_quarters_all[t] = std::move(sb_build.zero_quarters);

            dev.num_subblocks = (uint32_t)h_subblocks_all[t].size();
            dev.max_sb_regs = sb_build.max_sb_regs;
            dev.max_sb_hot_regs = sb_build.max_sb_hot_regs;
            dev.max_sb_gates = sb_build.max_sb_gates;
            dev.num_zero_quarters = (uint32_t)h_zero_quarters_all[t].size();

            if (bufs.subblocks.allocate(ctx->alloc, dev.num_subblocks) != 0) {
                ctx->pack_progs.clear();
                ctx->pack_prog_bufs.clear();
                write_err(err_buf, err_buf_len, "GPU OOM allocating pack program subblocks");
                return FLOCK_CUDA_ERR_OOM;
            }
            if (cudaMemcpyAsync(bufs.subblocks.ptr, h_subblocks_all[t].data(),
                                (size_t)dev.num_subblocks * sizeof(flock_union::GpuPackSubblockDesc),
                                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                ctx->pack_progs.clear();
                ctx->pack_prog_bufs.clear();
                write_err(err_buf, err_buf_len, "cudaMemcpyAsync failed uploading pack program subblocks");
                return FLOCK_CUDA_ERR_CUDA;
            }
            dev.d_subblocks = bufs.subblocks.ptr;

            if (!h_sb_in_words_all[t].empty()) {
                if (bufs.sb_in_words.allocate(ctx->alloc, h_sb_in_words_all[t].size()) != 0 ||
                    bufs.sb_in_map.allocate(ctx->alloc, h_sb_in_map_all[t].size()) != 0) {
                    ctx->pack_progs.clear();
                    ctx->pack_prog_bufs.clear();
                    write_err(err_buf, err_buf_len, "GPU OOM allocating pack program subblock input maps");
                    return FLOCK_CUDA_ERR_OOM;
                }
                if (cudaMemcpyAsync(bufs.sb_in_words.ptr, h_sb_in_words_all[t].data(),
                                    h_sb_in_words_all[t].size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
                    cudaMemcpyAsync(bufs.sb_in_map.ptr, h_sb_in_map_all[t].data(),
                                    h_sb_in_map_all[t].size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                    ctx->pack_progs.clear();
                    ctx->pack_prog_bufs.clear();
                    write_err(err_buf, err_buf_len, "cudaMemcpyAsync failed uploading pack program subblock input maps");
                    return FLOCK_CUDA_ERR_CUDA;
                }
                dev.d_sb_in_words = bufs.sb_in_words.ptr;
                dev.d_sb_in_map = bufs.sb_in_map.ptr;
            }
            if (!h_zero_quarters_all[t].empty()) {
                if (bufs.zero_quarters.allocate(ctx->alloc, h_zero_quarters_all[t].size()) != 0) {
                    ctx->pack_progs.clear();
                    ctx->pack_prog_bufs.clear();
                    write_err(err_buf, err_buf_len, "GPU OOM allocating pack program zero_quarters");
                    return FLOCK_CUDA_ERR_OOM;
                }
                if (cudaMemcpyAsync(bufs.zero_quarters.ptr, h_zero_quarters_all[t].data(),
                                    h_zero_quarters_all[t].size() * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                    ctx->pack_progs.clear();
                    ctx->pack_prog_bufs.clear();
                    write_err(err_buf, err_buf_len, "cudaMemcpyAsync failed uploading pack program zero_quarters");
                    return FLOCK_CUDA_ERR_CUDA;
                }
                dev.d_zero_quarters = bufs.zero_quarters.ptr;
            }
        } else {
            // Whole-program path: count hot registers (`acc_counts >= 2`) for adaptive
            // multi-warp hybrid planning, and frequency-remap registers if hybrid.
            const uint32_t sink_reg = p.num_regs - 1u;
            std::vector<uint64_t> acc_counts(p.num_regs, 0ull);
            if (p.num_regs > 2u) {
                for (uint32_t i = 0u; i < p.gates_len; ++i) {
                    const FlockPackGate& g = p.gates[i];
                    const uint32_t src_off = h_packed[i].src_off;
                    if (g.tag == flock_union::GPACK_TAG_INPUT) {
                        if (g.gate_dst < p.num_regs) acc_counts[g.gate_dst] += 1ull;
                    } else if (g.tag == flock_union::GPACK_TAG_LINEAR) {
                        for (uint32_t k = 0u; k < (uint32_t)g.len0; ++k) {
                            uint16_t s = p.sources[src_off + k];
                            if (s < p.num_regs) acc_counts[s] += 1ull;
                        }
                        if (g.expr0_dst < sink_reg) acc_counts[g.expr0_dst] += 1ull;
                        if (g.gate_dst < sink_reg && g.gate_dst != g.expr0_dst) acc_counts[g.gate_dst] += 1ull;
                    } else if (g.tag == flock_union::GPACK_TAG_PRODUCT) {
                        const uint32_t tot = (uint32_t)g.len0 + (uint32_t)g.len1;
                        for (uint32_t k = 0u; k < tot; ++k) {
                            uint16_t s = p.sources[src_off + k];
                            if (s < p.num_regs) acc_counts[s] += 1ull;
                        }
                        if (g.expr0_dst < sink_reg) acc_counts[g.expr0_dst] += 1ull;
                        if (g.expr1_dst < sink_reg) acc_counts[g.expr1_dst] += 1ull;
                        if (g.gate_dst < sink_reg) acc_counts[g.gate_dst] += 1ull;
                    } else {
                        for (uint32_t k = 0u; k < (uint32_t)g.len0; ++k) {
                            uint16_t s = p.sources[src_off + k];
                            if (s < p.num_regs) acc_counts[s] += 1ull;
                        }
                        if (g.expr0_dst < sink_reg) acc_counts[g.expr0_dst] += 1ull;
                    }
                }
                uint32_t hot = 0u;
                for (uint32_t r = 0u; r < sink_reg; ++r) {
                    if (acc_counts[r] >= 2ull) hot += 1u;
                }
                dev.hot_regs = hot;
            }

            const uint64_t remap_spill_budget =
                (ctx->vram_total >= (48ull << 30)) ? (768ull << 20) : (128ull << 20);
            const flock_union::GpackLaunchPlan plan_ab = flock_union::choose_gpu_pack_plan(
                p.n_t, p.num_regs, ctx->max_smem_optin, ctx->sm_count, ctx->l2_bytes, true,
                remap_spill_budget, 0u, dev.hot_regs);
            const bool do_remap = flock_union::is_hybrid_gpack_mode(plan_ab.mode) && (p.num_regs > 2u);
            if (do_remap) {
                std::vector<uint32_t> order(sink_reg);
                for (uint32_t r = 0u; r < sink_reg; ++r) order[r] = r;
                std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                    if (acc_counts[a] != acc_counts[b]) return acc_counts[a] > acc_counts[b];
                    return a < b;
                });
                std::vector<uint16_t> old_to_new(p.num_regs);
                for (uint32_t new_r = 0u; new_r < sink_reg; ++new_r) {
                    old_to_new[order[new_r]] = (uint16_t)new_r;
                }
                old_to_new[sink_reg] = (uint16_t)sink_reg;

                for (uint32_t i = 0u; i < p.gates_len; ++i) {
                    const FlockPackGate& g = p.gates[i];
                    const uint32_t e0 = (g.expr0_dst < p.num_regs) ? old_to_new[g.expr0_dst] : g.expr0_dst;
                    const uint32_t e1 = (g.expr1_dst < p.num_regs) ? old_to_new[g.expr1_dst] : g.expr1_dst;
                    const uint32_t gd = (g.gate_dst < p.num_regs) ? old_to_new[g.gate_dst] : g.gate_dst;
                    h_packed[i].expr_dsts = e0 | (e1 << 16);
                    h_packed[i].gate_dst = gd;
                }
                if (p.sources_len > 0) {
                    auto& h_src = h_sources_all[t];
                    h_src.resize(p.sources_len);
                    for (uint32_t k = 0u; k < p.sources_len; ++k) {
                        uint16_t s = p.sources[k];
                        h_src[k] = (s < p.num_regs) ? old_to_new[s] : s;
                    }
                    src_upload_ptr = h_src.data();
                }
                const uint32_t init_in = std::min<uint32_t>(p.input_u32s * 32u, p.num_regs);
                if (init_in > 0u) {
                    auto& h_in = h_in_to_reg_all[t];
                    h_in.resize(init_in);
                    for (uint32_t r = 0u; r < init_in; ++r) {
                        h_in[r] = old_to_new[r];
                    }
                    if (bufs.in_to_reg.allocate(ctx->alloc, init_in) != 0) {
                        ctx->pack_progs.clear();
                        ctx->pack_prog_bufs.clear();
                        write_err(err_buf, err_buf_len, "GPU OOM allocating pack program in_to_reg");
                        return FLOCK_CUDA_ERR_OOM;
                    }
                    if (cudaMemcpyAsync(bufs.in_to_reg.ptr, h_in.data(), (size_t)init_in * sizeof(uint16_t),
                                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                        ctx->pack_progs.clear();
                        ctx->pack_prog_bufs.clear();
                        write_err(err_buf, err_buf_len, "cudaMemcpyAsync failed uploading pack program in_to_reg");
                        return FLOCK_CUDA_ERR_CUDA;
                    }
                    dev.d_in_to_reg = bufs.in_to_reg.ptr;
                }
            }
        }

        if (bufs.gates.allocate(ctx->alloc, p.gates_len) != 0) {
            ctx->pack_progs.clear();
            ctx->pack_prog_bufs.clear();
            write_err(err_buf, err_buf_len, "GPU OOM allocating pack program gates");
            return FLOCK_CUDA_ERR_OOM;
        }
        if (cudaMemcpyAsync(bufs.gates.ptr, h_packed.data(), (size_t)p.gates_len * sizeof(flock_union::PackedGate16),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            ctx->pack_progs.clear();
            ctx->pack_prog_bufs.clear();
            write_err(err_buf, err_buf_len, "cudaMemcpyAsync failed uploading pack program gates");
            return FLOCK_CUDA_ERR_CUDA;
        }
        if (p.sources_len > 0) {
            if (bufs.sources.allocate(ctx->alloc, p.sources_len) != 0) {
                ctx->pack_progs.clear();
                ctx->pack_prog_bufs.clear();
                write_err(err_buf, err_buf_len, "GPU OOM allocating pack program sources");
                return FLOCK_CUDA_ERR_OOM;
            }
            if (cudaMemcpyAsync(bufs.sources.ptr, src_upload_ptr, (size_t)p.sources_len * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                ctx->pack_progs.clear();
                ctx->pack_prog_bufs.clear();
                write_err(err_buf, err_buf_len, "cudaMemcpyAsync failed uploading pack program sources");
                return FLOCK_CUDA_ERR_CUDA;
            }
        }
        dev.d_gates = bufs.gates.ptr;
        dev.d_sources = bufs.sources.ptr;
        dev.enabled = true;
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        ctx->pack_progs.clear();
        ctx->pack_prog_bufs.clear();
        write_err(err_buf, err_buf_len, "CUDA sync failed registering pack programs");
        return FLOCK_CUDA_ERR_CUDA;
    }
    ctx->arena.persistent_bytes = ctx->arena.live_bytes;
    return FLOCK_CUDA_OK;
}

int32_t flock_cuda_union_ctx_get_pack_staging(
    FlockUnionGpuContext* ctx,
    uint64_t min_u32s,
    uint32_t** out_ptr,
    char* err_buf,
    uint32_t err_buf_len)
{
    if (!ctx || !out_ptr) {
        write_err(err_buf, err_buf_len, "null ctx or out_ptr");
        return FLOCK_CUDA_ERR_NULL_PTR;
    }
    *out_ptr = nullptr;
    if (min_u32s == 0) {
        return FLOCK_CUDA_OK;
    }
    if (ctx->device_id >= 0) {
        cudaError_t se = cudaSetDevice(ctx->device_id);
        if (se != cudaSuccess) {
            write_err(err_buf, err_buf_len, cudaGetErrorString(se));
            return FLOCK_CUDA_ERR_CUDA;
        }
    }
    const size_t need_bytes = (size_t)min_u32s * sizeof(uint32_t);
    if (ctx->pinned_pack_bytes < need_bytes) {
        if (ctx->h_pinned_pack) {
            cudaFreeHost(ctx->h_pinned_pack);
            ctx->h_pinned_pack = nullptr;
            ctx->pinned_pack_bytes = 0;
        }
        if (cudaHostAlloc(&ctx->h_pinned_pack, need_bytes, cudaHostAllocDefault) != cudaSuccess) {
            write_err(err_buf, err_buf_len, "cudaHostAlloc failed for h_pinned_pack");
            return FLOCK_CUDA_ERR_OOM;
        }
        ctx->pinned_pack_bytes = need_bytes;
    }
    *out_ptr = reinterpret_cast<uint32_t*>(ctx->h_pinned_pack);
    return FLOCK_CUDA_OK;
}

int32_t flock_cuda_union_ctx_get_public_staging(
    FlockUnionGpuContext* ctx,
    uint64_t min_words,
    FlockF128** out_ptr,
    char* err_buf,
    uint32_t err_buf_len)
{
    if (!ctx || !out_ptr) {
        write_err(err_buf, err_buf_len, "null ctx or out_ptr");
        return FLOCK_CUDA_ERR_NULL_PTR;
    }
    *out_ptr = nullptr;
    if (min_words == 0) {
        return FLOCK_CUDA_OK;
    }
    if (ctx->device_id >= 0) {
        cudaError_t se = cudaSetDevice(ctx->device_id);
        if (se != cudaSuccess) {
            write_err(err_buf, err_buf_len, cudaGetErrorString(se));
            return FLOCK_CUDA_ERR_CUDA;
        }
    }
    if (ctx->pinned_public_cap < min_words) {
        if (ctx->h_pinned_public) {
            cudaFreeHost(ctx->h_pinned_public);
            ctx->h_pinned_public = nullptr;
            ctx->pinned_public_cap = 0;
        }
        // Cacheable pinned host RAM (cudaHostAllocDefault) so both host publics_digest reads
        // and PCIe DMA H2D run at full speed.
        if (cudaHostAlloc(&ctx->h_pinned_public,
                          (size_t)min_words * sizeof(FlockF128),
                          cudaHostAllocDefault) != cudaSuccess) {
            write_err(err_buf, err_buf_len, "cudaHostAlloc failed for h_pinned_public");
            return FLOCK_CUDA_ERR_OOM;
        }
        ctx->pinned_public_cap = min_words;
    }
    *out_ptr = ctx->h_pinned_public;
    return FLOCK_CUDA_OK;
}

int32_t flock_cuda_prove_union_circuit_gpu_pack(
    FlockUnionGpuContext* ctx,
    const FlockGpuPackTableInput* table_inputs,
    uint32_t num_tables,
    uint64_t q_len,
    const FlockF128* public_words,
    uint64_t num_public_words,
    FlockUnionProofOutput* out)
{
    if (!ctx || !out || (num_tables > 0 && !table_inputs)) {
        if (out) {
            std::memset(out, 0, sizeof(*out));
            write_err(out->error_msg, FLOCK_ERR_MSG_LEN, "null ctx, table_inputs, or out");
        }
        return FLOCK_CUDA_ERR_NULL_PTR;
    }
    std::memset(out, 0, sizeof(*out));

    if (ctx->device_id >= 0) {
        cudaError_t se = cudaSetDevice(ctx->device_id);
        if (se != cudaSuccess) {
            out->cuda_error = (int32_t)se;
            write_err(out->error_msg, FLOCK_ERR_MSG_LEN, cudaGetErrorString(se));
            return FLOCK_CUDA_ERR_CUDA;
        }
    }
    if (num_public_words != ctx->wiring.num_public_words) {
        write_err(out->error_msg, FLOCK_ERR_MSG_LEN, "num_public_words does not match circuit");
        return FLOCK_CUDA_ERR_INVALID_ARG;
    }
    if (num_public_words > 0 && !public_words) {
        write_err(out->error_msg, FLOCK_ERR_MSG_LEN, "public_words is NULL");
        return FLOCK_CUDA_ERR_NULL_PTR;
    }
    if (num_tables != ctx->tables.size()) {
        write_err(out->error_msg, FLOCK_ERR_MSG_LEN, "num_tables does not match circuit tables");
        return FLOCK_CUDA_ERR_INVALID_ARG;
    }
    if (!ctx->pack_progs.empty() && num_tables != ctx->pack_progs.size()) {
        write_err(out->error_msg, FLOCK_ERR_MSG_LEN, "num_tables does not match registered pack programs");
        return FLOCK_CUDA_ERR_INVALID_ARG;
    }

    auto t_total_start = std::chrono::steady_clock::now();
    ctx->arena.reset_peak_to_current();

    // Start multi-threaded publics_digest immediately on CPU so it finishes completely
    // during GPU gpack + L0 commit (zero idle GPU gap before statement binding).
    AsyncPublicsDigest pub_dig_task;
    pub_dig_task.start(public_words, num_public_words);

    auto fail_with = [&](int32_t code, const char* msg) -> int32_t {
        cudaError_t le = cudaGetLastError();
        out->cuda_error = (int32_t)le;
        out->peak_vram_bytes = ctx->arena.get_peak_bytes();
        write_err(out->error_msg, FLOCK_ERR_MSG_LEN, msg);
        return code;
    };

    uint32_t k0 = ctx->pcs.initial_k;
    uint32_t c0 = ctx->pcs.initial_log_msg_cols;
    uint32_t num_lanes = (ctx->pcs.num_lanes == 0) ? (1u << k0) : ctx->pcs.num_lanes;
    uint64_t lane_words = 1ull << c0;
    uint64_t total_q_alloc = std::max<uint64_t>(ctx->committed_words, (uint64_t)num_lanes * lane_words);
    if (q_len > total_q_alloc) {
        return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "q_len exceeds committed_words capacity");
    }

    flock_union::DevBuf<F128> d_q(ctx->alloc);
    if (int rc = d_q.allocate(ctx->alloc, total_q_alloc)) {
        return fail_with(rc, "GPU OOM allocating d_q");
    }
    bool copy_stream_used = false;
    if (total_q_alloc > q_len) {
        copy_stream_used = true;
        if (cudaMemsetAsync(d_q.ptr + q_len, 0, (total_q_alloc - q_len) * sizeof(F128), ctx->copy_stream) != cudaSuccess) {
            return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemsetAsync failed on d_q tail");
        }
    }

    if (ctx->vram_total < (40ull << 30)) {
        ctx->arena.release_transient_cache();
    }
    const uint64_t ab_bytes = 2ull * q_len * sizeof(F128);
    const bool smem_ok_ab = (ctx->max_smem_optin >= (int)flock_union::GPACK_AB_SMEM_BYTES);
    size_t cur_vram_free = 0, cur_vram_total = 0;
    const bool has_mem_info = (cudaMemGetInfo(&cur_vram_free, &cur_vram_total) == cudaSuccess);
    // Reserve >= 10.5 GiB headroom after d_q + AB for L0 commit + ZC Pass 2 (d_a_cur/d_b_cur ~ 7.5 GiB at m=36).
    const uint64_t ab_headroom = 10752ull << 20; // 10.5 GiB
    const bool vram_fits_full_ab = (ab_bytes <= (256ull << 20)) ||
        (ctx->vram_total >= (48ull << 30) && ab_bytes + (24ull << 30) <= ctx->vram_total) ||
        (has_mem_info && cur_vram_free >= ab_bytes + ab_headroom);
    const bool precompute_full_ab = smem_ok_ab && (q_len > 0) && (ctx->nu >= 6u) && vram_fits_full_ab;
    // On 32 GiB GPUs where full AB (15 GiB) exceeds free - 10.5 GiB, cache the heaviest tables
    // (Blake3 + Fp2Mul + ScalarMul, ~12.2 GiB = >93% of eval_ab work) in compact partial AB buffers.
    const uint64_t partial_ab_budget = (!precompute_full_ab && has_mem_info && cur_vram_free > ab_headroom + (256ull << 20))
        ? (cur_vram_free - ab_headroom)
        : (256ull << 20);

    struct GpuPackJob {
        uint32_t t;
        uint64_t work;
    };
    struct Blake3GpuJob {
        uint32_t t;
        uint64_t dense_word_start;
        uint64_t n_t;
        uint32_t used_cols;
        uint64_t in_off;
    };
    struct KeccakGpuJob {
        uint32_t t;
        uint64_t dense_word_start;
        uint64_t n_t;
        uint32_t used_cols;
        uint64_t in_off;
    };
    struct Fp64SimpleGpuJob {
        uint32_t t;
        uint64_t dense_word_start;
        uint64_t n_t;
        uint32_t used_cols;
        uint64_t in_off;
    };
    struct Fp64SlotDotGpuJob {
        uint32_t t;
        uint64_t dense_word_start;
        uint64_t n_t;
        uint32_t used_cols;
        uint64_t row_off;
        uint64_t chunk_off;
        uint64_t num_chunks;
    };
    struct Fp64Ext2SlotDotGpuJob {
        uint32_t t;
        uint64_t dense_word_start;
        uint64_t n_t;
        uint32_t used_cols;
        uint64_t row_off;
        uint64_t wchunk_off;
        uint64_t num_wchunks;
        uint64_t xchunk_off;
        uint64_t num_xchunks;
    };
    std::vector<GpuPackJob> gpu_jobs;
    std::vector<Blake3GpuJob> b3_jobs;
    std::vector<KeccakGpuJob> kec_jobs;
    std::vector<Fp64SimpleGpuJob> fp64_mul_jobs;
    std::vector<Fp64SimpleGpuJob> fp64_mul2_jobs;
    std::vector<Fp64SimpleGpuJob> fp64_ext2_mul_jobs;
    std::vector<Fp64SlotDotGpuJob> fp64_sd_jobs;
    std::vector<Fp64Ext2SlotDotGpuJob> fp64_e2sd_jobs;
    std::vector<uint64_t> gpu_in_off(num_tables, 0ull);
    uint64_t total_in_u32s = 0ull;
    uint64_t total_b3_rows = 0ull;
    uint64_t total_kec_rows = 0ull;
    uint64_t total_fp64_mul_rows = 0ull;
    uint64_t total_fp64_mul2_rows = 0ull;
    uint64_t total_fp64_ext2_mul_rows = 0ull;
    uint64_t total_fp64_sd_rows = 0ull;
    uint64_t total_fp64_sd_chunks = 0ull;
    uint64_t total_fp64_e2sd_rows = 0ull;
    uint64_t total_fp64_e2sd_wchunks = 0ull;
    uint64_t total_fp64_e2sd_xchunks = 0ull;
    uint64_t host_ab_total = 0ull;
    std::vector<uint64_t> host_ab_off(num_tables, 0ull);
    std::vector<uint8_t> has_partial_ab(num_tables, 0u);

    for (uint32_t t = 0; t < num_tables; ++t) {
        const auto& ti = table_inputs[t];
        if (ti.mode == FLOCK_PACK_SKIP || ti.len == 0) {
            continue;
        }
        if (!ti.data) {
            return fail_with(FLOCK_CUDA_ERR_NULL_PTR, "null table_inputs[t].data");
        }
        if (ti.mode == FLOCK_PACK_GPU) {
            if (t >= ctx->pack_progs.size() || !ctx->pack_progs[t].enabled) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "FLOCK_PACK_GPU requested for unregistered table");
            }
            const auto& prog = ctx->pack_progs[t];
            const uint64_t expect_u32s = (uint64_t)prog.n_t * (uint64_t)prog.input_u32s;
            if (ti.len != expect_u32s) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "GPU pack input_u32s length mismatch");
            }
            if (prog.dense_word_start + (uint64_t)prog.real_used_words * (uint64_t)prog.n_t > q_len) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "FLOCK_PACK_GPU range exceeds q_len");
            }
            gpu_in_off[t] = total_in_u32s;
            total_in_u32s += (ti.len + 3ull) & ~3ull;
            const uint64_t plan_budget =
                (ctx->vram_total >= (48ull << 30)) ? (768ull << 20) : (128ull << 20);
            const flock_union::GpackLaunchPlan est_plan = flock_union::choose_gpu_pack_plan_for_prog(
                prog, ctx->max_smem_optin, ctx->sm_count, ctx->l2_bytes,
                precompute_full_ab, plan_budget);
            const uint64_t conc = (uint64_t)std::max(ctx->sm_count, 32) *
                (uint64_t)std::max<uint32_t>(1u, std::min<uint32_t>(4u, est_plan.target_bps));
            const uint64_t waves = (est_plan.total_tiles > 0)
                ? (((uint64_t)est_plan.total_tiles + conc - 1ull) / conc)
                : 1ull;
            const uint64_t k_par = (uint64_t)std::max<uint32_t>(1u, est_plan.coop_k);
            const uint64_t eff_gates = (prog.num_subblocks > 0u)
                ? (uint64_t)prog.max_sb_gates : (uint64_t)prog.gates_len;
            const uint64_t eff_sources = (prog.num_subblocks > 0u)
                ? (((uint64_t)prog.sources_len + (uint64_t)prog.num_subblocks - 1ull) / (uint64_t)prog.num_subblocks)
                : (uint64_t)prog.sources_len;
            const uint64_t per_wave_work =
                eff_gates + (eff_sources + k_par - 1ull) / k_par;
            gpu_jobs.push_back(GpuPackJob{t, per_wave_work * waves});
        } else if (ti.mode == FLOCK_PACK_BLAKE3_GPU) {
            const auto& tbl = ctx->tables[t];
            if (tbl.k_log != B3_K_LOG || tbl.useful_bits != B3_USEFUL_BITS ||
                tbl.used_cols < B3_USEFUL_F128 || tbl.used_cols > B3_F128_PER_BLOCK) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_BLAKE3_GPU table geometry does not match Option-F BLAKE3");
            }
            if (ti.len != tbl.n_t) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_BLAKE3_GPU len does not match table n_t");
            }
            if (ti.dense_word_start != tbl.dense_word_start) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_BLAKE3_GPU dense_word_start does not match table");
            }
            const uint64_t t_words = (uint64_t)tbl.used_cols * ti.len;
            if (ti.dense_word_start + t_words > q_len) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "FLOCK_PACK_BLAKE3_GPU range exceeds q_len");
            }
            b3_jobs.push_back(Blake3GpuJob{t, ti.dense_word_start, ti.len, tbl.used_cols, total_b3_rows});
            total_b3_rows += ti.len;
            if (!precompute_full_ab && ctx->nu >= 6u) {
                // Prioritize 48.3M-nnz Blake3 tables first in partial AB cache so zerocheck skips eval_ab.
                if (t_words > 0 && 2ull * (host_ab_total + t_words) * sizeof(F128) <= partial_ab_budget) {
                    host_ab_off[t] = host_ab_total;
                    host_ab_total += t_words;
                    has_partial_ab[t] = 1u;
                }
            }
        } else if (ti.mode == FLOCK_PACK_KECCAK_GPU) {
            const auto& tbl = ctx->tables[t];
            if (tbl.k_log != KEC_K_LOG || tbl.useful_bits != KEC_USEFUL_BITS ||
                tbl.used_cols < KEC_USEFUL_F128 || tbl.used_cols > KEC_F128_PER_BLOCK) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_KECCAK_GPU table geometry does not match KeccakF1600Gpu");
            }
            if (ti.len != tbl.n_t) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_KECCAK_GPU len does not match table n_t");
            }
            if (ti.dense_word_start != tbl.dense_word_start) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_KECCAK_GPU dense_word_start does not match table");
            }
            const uint64_t t_words = (uint64_t)tbl.used_cols * ti.len;
            if (ti.dense_word_start + t_words > q_len) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "FLOCK_PACK_KECCAK_GPU range exceeds q_len");
            }
            kec_jobs.push_back(KeccakGpuJob{t, ti.dense_word_start, ti.len, tbl.used_cols, total_kec_rows});
            total_kec_rows += ti.len;
            if (!precompute_full_ab && ctx->nu >= 6u) {
                if (t_words > 0 && 2ull * (host_ab_total + t_words) * sizeof(F128) <= partial_ab_budget) {
                    host_ab_off[t] = host_ab_total;
                    host_ab_total += t_words;
                    has_partial_ab[t] = 1u;
                }
            }
        } else if (ti.mode == FLOCK_PACK_FP64_MUL_GPU) {
            const auto& tbl = ctx->tables[t];
            if (tbl.k_log != FP64_MUL_K_LOG || tbl.useful_bits != FP64_MUL_USEFUL_BITS ||
                tbl.used_cols < FP64_MUL_USEFUL_F128 || tbl.used_cols > FP64_MUL_F128_PER_BLOCK) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_MUL_GPU table geometry does not match Fp64PseudoMersenneMul");
            }
            if (ti.len != tbl.n_t || ti.dense_word_start != tbl.dense_word_start) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_MUL_GPU len or dense_word_start mismatch");
            }
            const uint64_t t_words = (uint64_t)tbl.used_cols * ti.len;
            if (ti.dense_word_start + t_words > q_len) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "FLOCK_PACK_FP64_MUL_GPU range exceeds q_len");
            }
            fp64_mul_jobs.push_back(Fp64SimpleGpuJob{t, ti.dense_word_start, ti.len, tbl.used_cols, total_fp64_mul_rows});
            total_fp64_mul_rows += ti.len;
            if (!precompute_full_ab && ctx->nu >= 6u && t_words > 0 &&
                2ull * (host_ab_total + t_words) * sizeof(F128) <= partial_ab_budget) {
                host_ab_off[t] = host_ab_total;
                host_ab_total += t_words;
                has_partial_ab[t] = 1u;
            }
        } else if (ti.mode == FLOCK_PACK_FP64_MUL2_GPU) {
            const auto& tbl = ctx->tables[t];
            if (tbl.k_log != FP64_MUL2_K_LOG || tbl.useful_bits != FP64_MUL2_USEFUL_BITS ||
                tbl.used_cols < FP64_MUL2_USEFUL_F128 || tbl.used_cols > FP64_MUL2_F128_PER_BLOCK) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_MUL2_GPU table geometry does not match Fp64Mul2");
            }
            if (ti.len != tbl.n_t || ti.dense_word_start != tbl.dense_word_start) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_MUL2_GPU len or dense_word_start mismatch");
            }
            const uint64_t t_words = (uint64_t)tbl.used_cols * ti.len;
            if (ti.dense_word_start + t_words > q_len) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "FLOCK_PACK_FP64_MUL2_GPU range exceeds q_len");
            }
            fp64_mul2_jobs.push_back(Fp64SimpleGpuJob{t, ti.dense_word_start, ti.len, tbl.used_cols, total_fp64_mul2_rows});
            total_fp64_mul2_rows += ti.len;
            if (!precompute_full_ab && ctx->nu >= 6u && t_words > 0 &&
                2ull * (host_ab_total + t_words) * sizeof(F128) <= partial_ab_budget) {
                host_ab_off[t] = host_ab_total;
                host_ab_total += t_words;
                has_partial_ab[t] = 1u;
            }
        } else if (ti.mode == FLOCK_PACK_FP64_EXT2_MUL_GPU) {
            const auto& tbl = ctx->tables[t];
            if (tbl.k_log != FP64_EXT2_MUL_K_LOG || tbl.useful_bits != FP64_EXT2_MUL_USEFUL_BITS ||
                tbl.used_cols < FP64_EXT2_MUL_USEFUL_F128 || tbl.used_cols > FP64_EXT2_MUL_F128_PER_BLOCK) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_EXT2_MUL_GPU table geometry does not match Fp64Ext2Mul");
            }
            if (ti.len != tbl.n_t || ti.dense_word_start != tbl.dense_word_start) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_EXT2_MUL_GPU len or dense_word_start mismatch");
            }
            const uint64_t t_words = (uint64_t)tbl.used_cols * ti.len;
            if (ti.dense_word_start + t_words > q_len) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "FLOCK_PACK_FP64_EXT2_MUL_GPU range exceeds q_len");
            }
            fp64_ext2_mul_jobs.push_back(Fp64SimpleGpuJob{t, ti.dense_word_start, ti.len, tbl.used_cols, total_fp64_ext2_mul_rows});
            total_fp64_ext2_mul_rows += ti.len;
            if (!precompute_full_ab && ctx->nu >= 6u && t_words > 0 &&
                2ull * (host_ab_total + t_words) * sizeof(F128) <= partial_ab_budget) {
                host_ab_off[t] = host_ab_total;
                host_ab_total += t_words;
                has_partial_ab[t] = 1u;
            }
        } else if (ti.mode == FLOCK_PACK_FP64_SLOT_DOT_GPU) {
            const auto& tbl = ctx->tables[t];
            if (tbl.k_log != FP64_SD_K_LOG || tbl.useful_bits != FP64_SD_USEFUL_BITS ||
                tbl.used_cols != FP64_SD_USEFUL_F128) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_SLOT_DOT_GPU table geometry does not match Fp64SlotDot");
            }
            if (ti.len != tbl.n_t || ti.dense_word_start != tbl.dense_word_start) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_SLOT_DOT_GPU len or dense_word_start mismatch");
            }
            const auto* desc = reinterpret_cast<const FlockFp64SlotDotInput*>(ti.data);
            if (!desc->rows || !desc->chunks || desc->num_rows != tbl.n_t || desc->num_chunks == 0) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_SLOT_DOT_GPU invalid descriptor pointers or counts");
            }
            const uint64_t t_words = (uint64_t)tbl.used_cols * ti.len;
            if (ti.dense_word_start + t_words > q_len) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "FLOCK_PACK_FP64_SLOT_DOT_GPU range exceeds q_len");
            }
            fp64_sd_jobs.push_back(Fp64SlotDotGpuJob{
                t, ti.dense_word_start, ti.len, tbl.used_cols,
                total_fp64_sd_rows, total_fp64_sd_chunks, desc->num_chunks});
            total_fp64_sd_rows += desc->num_rows;
            total_fp64_sd_chunks += desc->num_chunks;
            if (!precompute_full_ab && ctx->nu >= 6u && t_words > 0 &&
                2ull * (host_ab_total + t_words) * sizeof(F128) <= partial_ab_budget) {
                host_ab_off[t] = host_ab_total;
                host_ab_total += t_words;
                has_partial_ab[t] = 1u;
            }
        } else if (ti.mode == FLOCK_PACK_FP64_EXT2_SLOT_DOT_GPU) {
            const auto& tbl = ctx->tables[t];
            if (tbl.k_log != FP64_E2SD_K_LOG || tbl.useful_bits != FP64_E2SD_USEFUL_BITS ||
                tbl.used_cols != FP64_E2SD_USEFUL_F128) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_EXT2_SLOT_DOT_GPU table geometry does not match Fp64Ext2SlotDot");
            }
            if (ti.len != tbl.n_t || ti.dense_word_start != tbl.dense_word_start) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_EXT2_SLOT_DOT_GPU len or dense_word_start mismatch");
            }
            const auto* desc = reinterpret_cast<const FlockFp64Ext2SlotDotInput*>(ti.data);
            if (!desc->rows || !desc->w_chunks || !desc->x_chunks ||
                desc->num_rows != tbl.n_t || desc->num_w_chunks == 0 || desc->num_x_chunks == 0) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                 "FLOCK_PACK_FP64_EXT2_SLOT_DOT_GPU invalid descriptor pointers or counts");
            }
            const uint64_t t_words = (uint64_t)tbl.used_cols * ti.len;
            if (ti.dense_word_start + t_words > q_len) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "FLOCK_PACK_FP64_EXT2_SLOT_DOT_GPU range exceeds q_len");
            }
            fp64_e2sd_jobs.push_back(Fp64Ext2SlotDotGpuJob{
                t, ti.dense_word_start, ti.len, tbl.used_cols,
                total_fp64_e2sd_rows, total_fp64_e2sd_wchunks, desc->num_w_chunks,
                total_fp64_e2sd_xchunks, desc->num_x_chunks});
            total_fp64_e2sd_rows += desc->num_rows;
            total_fp64_e2sd_wchunks += desc->num_w_chunks;
            total_fp64_e2sd_xchunks += desc->num_x_chunks;
            if (!precompute_full_ab && ctx->nu >= 6u && t_words > 0 &&
                2ull * (host_ab_total + t_words) * sizeof(F128) <= partial_ab_budget) {
                host_ab_off[t] = host_ab_total;
                host_ab_total += t_words;
                has_partial_ab[t] = 1u;
            }
        } else if (ti.mode == FLOCK_PACK_HOST_WORDS) {
            if (ti.dense_word_start + ti.len > q_len) {
                return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "HOST_WORDS range exceeds q_len");
            }
            if (!precompute_full_ab && ti.a_data && ti.b_data) {
                // Prioritize host-packed tables first in partial AB cache.
                if (2ull * (host_ab_total + ti.len) * sizeof(F128) <= partial_ab_budget) {
                    host_ab_off[t] = host_ab_total;
                    host_ab_total += ti.len;
                    has_partial_ab[t] = 1u;
                }
            }
        } else {
            return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "unknown FlockGpuPackMode");
        }
    }

    // LPT-sort GPU jobs once; on < 48 GiB GPUs greedily assign remaining partial_ab_budget
    // to the heaviest GPU-packed tables (e.g. Fp2Mul + ScalarMul) so they emit (z, a, b) in 1 pass.
    std::sort(gpu_jobs.begin(), gpu_jobs.end(),
              [](const GpuPackJob& a, const GpuPackJob& b) { return a.work > b.work; });
    if (!precompute_full_ab && smem_ok_ab && ctx->nu >= 6u) {
        for (const auto& j : gpu_jobs) {
            const auto& prog = ctx->pack_progs[j.t];
            uint64_t t_words = (uint64_t)prog.real_used_words * (uint64_t)prog.n_t;
            if (t_words > 0 && 2ull * (host_ab_total + t_words) * sizeof(F128) <= partial_ab_budget) {
                host_ab_off[j.t] = host_ab_total;
                host_ab_total += t_words;
                has_partial_ab[j.t] = 1u;
            }
        }
    }

    flock_union::DevBuf<F128> d_a_pre(ctx->alloc), d_b_pre(ctx->alloc);
    std::vector<uint8_t> pre_full_ready(num_tables, 0u);
    flock_union::DevBuf<F128> d_host_a_all(ctx->alloc), d_host_b_all(ctx->alloc);
    std::vector<const F128*> d_a_table_pre(num_tables, nullptr);
    std::vector<const F128*> d_b_table_pre(num_tables, nullptr);
    bool use_table_pre = false;

    if (precompute_full_ab) {
        if (int rc = d_a_pre.allocate(ctx->alloc, q_len)) {
            return fail_with(rc, "GPU OOM allocating d_a_pre");
        }
        if (int rc = d_b_pre.allocate(ctx->alloc, q_len)) {
            return fail_with(rc, "GPU OOM allocating d_b_pre");
        }
    } else if (host_ab_total > 0) {
        if (d_host_a_all.allocate(ctx->alloc, host_ab_total) == 0 &&
            d_host_b_all.allocate(ctx->alloc, host_ab_total) == 0) {
            for (uint32_t t = 0; t < num_tables; ++t) {
                if (has_partial_ab[t]) {
                    d_a_table_pre[t] = d_host_a_all.ptr + host_ab_off[t];
                    d_b_table_pre[t] = d_host_b_all.ptr + host_ab_off[t];
                    use_table_pre = true;
                }
            }
        } else {
            d_host_a_all.reset();
            d_host_b_all.reset();
        }
    }

    {
        flock_union::DevBuf<uint32_t> d_pack_in_all(ctx->alloc);
        flock_union::DevBuf<uint32_t> d_reg_spill_all(ctx->alloc);

        // 1. Concurrent multi-stream scheduling across `GATE_PACK_STREAMS` (`pack_streams[0..3]`)
        //    for GateProgram tables + dedicated native streams (`pack_streams[4..7]` and `ctx->stream`)
        //    for native Fp64/BLAKE3/Keccak packers. All tables write strictly disjoint slices of
        //    `d_q` / `d_a` / `d_b` and use independent staging/spill buffers.
        constexpr int NS = FlockUnionGpuContext::GATE_PACK_STREAMS;
        constexpr int TOTAL_PACK_NS = FlockUnionGpuContext::PACK_STREAMS;
        bool pack_stream_used[TOTAL_PACK_NS] = {};
        std::vector<uint32_t> smem_stream_jobs[NS];
        uint64_t smem_stream_load[NS] = {};
        std::vector<uint32_t> hybrid_stream_jobs[NS];
        uint64_t hybrid_stream_load[NS] = {};
        uint64_t stream_spill_u32s[NS] = {};
        uint64_t stream_spill_off[NS] = {};
        const uint64_t primary_spill_budget =
            (ctx->vram_total >= (48ull << 30)) ? (768ull << 20) : (128ull << 20);
        const uint64_t aux_spill_budget = 128ull << 20;
        const uint32_t sat_grid_thresh = (uint32_t)std::max(ctx->sm_count / 2, 16);

        std::vector<GpuPackJob> nonsat_hybrid_jobs;
        nonsat_hybrid_jobs.reserve(gpu_jobs.size());
        const bool has_sat_hybrid = std::any_of(gpu_jobs.begin(), gpu_jobs.end(), [&](const GpuPackJob& j) {
            const bool t_write_ab = precompute_full_ab || (use_table_pre && d_a_table_pre[j.t] != nullptr);
            const flock_union::GpackLaunchPlan p = flock_union::choose_gpu_pack_plan_for_prog(
                ctx->pack_progs[j.t], ctx->max_smem_optin, ctx->sm_count, ctx->l2_bytes,
                t_write_ab, primary_spill_budget);
            return flock_union::is_hybrid_gpack_mode(p.mode) && p.grid >= sat_grid_thresh;
        });
        const int smem_s_start = (has_sat_hybrid && NS > 1) ? 1 : 0;
        struct SmemJobInfo {
            uint32_t t;
            uint64_t work;
            uint32_t grid;
            uint64_t per_blk_work;
        };
        std::vector<SmemJobInfo> smem_low_grid_jobs;
        std::vector<SmemJobInfo> smem_sat_jobs;
        smem_low_grid_jobs.reserve(gpu_jobs.size());
        smem_sat_jobs.reserve(gpu_jobs.size());
        for (const auto& j : gpu_jobs) {
            const bool t_write_ab = precompute_full_ab || (use_table_pre && d_a_table_pre[j.t] != nullptr);
            const flock_union::GpackLaunchPlan plan0 = flock_union::choose_gpu_pack_plan_for_prog(
                ctx->pack_progs[j.t],
                ctx->max_smem_optin,
                ctx->sm_count,
                ctx->l2_bytes,
                t_write_ab,
                primary_spill_budget);
            if (!flock_union::is_hybrid_gpack_mode(plan0.mode)) {
                const uint32_t g = std::max<uint32_t>(1u, plan0.grid);
                SmemJobInfo sj{j.t, j.work, g, j.work / (uint64_t)g};
                if (g < (uint32_t)ctx->sm_count) {
                    smem_low_grid_jobs.push_back(sj);
                } else {
                    smem_sat_jobs.push_back(sj);
                }
            } else if (plan0.grid >= sat_grid_thresh) {
                hybrid_stream_jobs[0].push_back(j.t);
                hybrid_stream_load[0] += j.work;
                if (plan0.total_scratch_u32s > stream_spill_u32s[0]) {
                    stream_spill_u32s[0] = plan0.total_scratch_u32s;
                }
            } else {
                nonsat_hybrid_jobs.push_back(j);
            }
        }
        std::sort(smem_low_grid_jobs.begin(), smem_low_grid_jobs.end(),
                  [](const SmemJobInfo& a, const SmemJobInfo& b) { return a.per_blk_work > b.per_blk_work; });
        for (const auto& sj : smem_low_grid_jobs) {
            int best_s = smem_s_start;
            for (int s = smem_s_start + 1; s < NS; ++s) {
                if (smem_stream_load[s] < smem_stream_load[best_s]) best_s = s;
            }
            smem_stream_jobs[best_s].push_back(sj.t);
            smem_stream_load[best_s] += sj.work;
        }
        for (const auto& sj : smem_sat_jobs) {
            int best_s = smem_s_start;
            for (int s = smem_s_start + 1; s < NS; ++s) {
                if (smem_stream_load[s] < smem_stream_load[best_s]) best_s = s;
            }
            smem_stream_jobs[best_s].push_back(sj.t);
            smem_stream_load[best_s] += sj.work;
        }
        const int aux_start = hybrid_stream_jobs[0].empty() ? 0 : 1;
        for (const auto& j : nonsat_hybrid_jobs) {
            int best_s = aux_start;
            for (int s = aux_start + 1; s < NS; ++s) {
                if (hybrid_stream_load[s] < hybrid_stream_load[best_s]) best_s = s;
            }
            hybrid_stream_jobs[best_s].push_back(j.t);
            hybrid_stream_load[best_s] += j.work;
            const bool t_write_ab = precompute_full_ab || (use_table_pre && d_a_table_pre[j.t] != nullptr);
            const uint64_t budget = (best_s == 0) ? primary_spill_budget : aux_spill_budget;
            uint64_t need = flock_union::choose_gpu_pack_plan_for_prog(
                ctx->pack_progs[j.t],
                ctx->max_smem_optin,
                ctx->sm_count,
                ctx->l2_bytes,
                t_write_ab,
                budget).total_scratch_u32s;
            if (need > stream_spill_u32s[best_s]) stream_spill_u32s[best_s] = need;
        }
        uint64_t total_spill_u32s = 0ull;
        for (int s = 0; s < NS; ++s) {
            stream_spill_off[s] = total_spill_u32s;
            total_spill_u32s += stream_spill_u32s[s];
        }

        const char* gpack_prof_env = std::getenv("FLOCK_GPACK_PROFILE");
        const bool gpack_profile = (gpack_prof_env != nullptr && gpack_prof_env[0] != '\0' && gpack_prof_env[0] != '0');
        struct GpackProfRecord {
            uint32_t t;
            int stream_idx;
            // 0 = GateProg, 1 = Blake3Gpu, 2 = KeccakGpu,
            // 3 = Fp64MulGpu, 4 = Fp64Mul2Gpu, 5 = Fp64Ext2MulGpu,
            // 6 = Fp64SlotDotGpu, 7 = Fp64Ext2SlotDotGpu
            uint8_t kind;
            uint32_t n_t;
            uint32_t gates_len;
            uint32_t num_regs;
            flock_union::GpackLaunchPlan plan;
            cudaEvent_t ev_start = nullptr;
            cudaEvent_t ev_stop = nullptr;
        };
        std::vector<GpackProfRecord> gpack_prof_recs;
        if (gpack_profile) {
            gpack_prof_recs.reserve(gpu_jobs.size() + b3_jobs.size() + kec_jobs.size() +
                                    fp64_mul_jobs.size() + fp64_mul2_jobs.size() +
                                    fp64_ext2_mul_jobs.size() + fp64_sd_jobs.size() +
                                    fp64_e2sd_jobs.size());
        }
        auto destroy_prof_events = [&]() {
            for (auto& rec : gpack_prof_recs) {
                if (rec.ev_start) cudaEventDestroy(rec.ev_start);
                if (rec.ev_stop) cudaEventDestroy(rec.ev_stop);
            }
            gpack_prof_recs.clear();
        };
        auto sync_and_cleanup_on_err = [&]() {
            for (int s = 0; s < TOTAL_PACK_NS; ++s) {
                if (pack_stream_used[s]) cudaStreamSynchronize(ctx->pack_streams[s]);
            }
            cudaStreamSynchronize(ctx->copy_stream);
            cudaStreamSynchronize(ctx->stream);
            destroy_prof_events();
        };

        // 2a. Launch heaviest native direct-to-dense GPU packers FIRST across dedicated
        //     streams so the critical path (`Fp64Ext2Mul`) and low-SM straggler (`Fp64SlotDot`)
        //     begin at t=0ms while CPU stages remaining native & GateProgram inputs:
        //       ctx->stream:     Fp64Ext2Mul (launched first)
        //       pack_streams[4]: Fp64SlotDot (high-priority stream, overlaps inside Fp64Ext2Mul)
        //       pack_streams[5]: Fp64Mul2
        //       pack_streams[6]: Fp64PseudoMersenneMul (independent from Fp64Mul2)
        //       pack_streams[7]: Fp64Ext2SlotDot
        //       pack_streams[8]: BLAKE3
        //       pack_streams[9]: KeccakF1600
        auto resolve_ab_slots = [&](uint32_t t, uint64_t dense_word_start, F128*& a_slot, F128*& b_slot) {
            a_slot = nullptr;
            b_slot = nullptr;
            if (precompute_full_ab) {
                a_slot = d_a_pre.ptr + dense_word_start;
                b_slot = d_b_pre.ptr + dense_word_start;
            } else if (use_table_pre && d_a_table_pre[t] && d_b_table_pre[t]) {
                a_slot = const_cast<F128*>(d_a_table_pre[t]);
                b_slot = const_cast<F128*>(d_b_table_pre[t]);
            }
        };
        auto begin_native_prof = [&](uint32_t t, uint8_t kind, uint64_t n_t, uint32_t used_cols,
                                     int s_idx, cudaStream_t strm) -> GpackProfRecord* {
            if (!gpack_profile) return nullptr;
            GpackProfRecord r{};
            r.t = t;
            r.stream_idx = s_idx;
            r.kind = kind;
            r.n_t = (uint32_t)n_t;
            r.gates_len = used_cols * 128u;
            r.num_regs = 0;
            cudaEventCreate(&r.ev_start);
            cudaEventCreate(&r.ev_stop);
            gpack_prof_recs.push_back(r);
            GpackProfRecord* prec = &gpack_prof_recs.back();
            cudaEventRecord(prec->ev_start, strm);
            return prec;
        };

        // High-priority Stream 4: Fp64SlotDot (tiny host copy <0.1ms; grabs few SMs at t=0ms)
        if (total_fp64_sd_rows > 0) {
            constexpr int S_SD = 4;
            cudaStream_t strm = ctx->pack_streams[S_SD];
            if (int rc = ctx->fp64_sd_rows_buf.ensure(ctx->alloc, total_fp64_sd_rows)) {
                sync_and_cleanup_on_err();
                return fail_with(rc, "OOM allocating Fp64SlotDot row staging");
            }
            if (int rc = ctx->fp64_sd_chunks_buf.ensure(ctx->alloc, total_fp64_sd_chunks)) {
                sync_and_cleanup_on_err();
                return fail_with(rc, "OOM allocating Fp64SlotDot chunk staging");
            }
            for (const auto& sj : fp64_sd_jobs) {
                const auto* desc = reinterpret_cast<const FlockFp64SlotDotInput*>(table_inputs[sj.t].data);
                for (uint64_t r = 0; r < sj.n_t; ++r) {
                    if (desc->rows[r].chunk >= desc->num_chunks) {
                        sync_and_cleanup_on_err();
                        return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                         "FLOCK_PACK_FP64_SLOT_DOT_GPU chunk index out of bounds");
                    }
                }
                std::memcpy(ctx->fp64_sd_rows_buf.h_pinned + sj.row_off, desc->rows,
                            (size_t)sj.n_t * sizeof(FlockFp64SlotDotRow));
                std::memcpy(ctx->fp64_sd_chunks_buf.h_pinned + sj.chunk_off, desc->chunks,
                            (size_t)sj.num_chunks * sizeof(FlockFp64SlotDotChunk));
            }
            pack_stream_used[S_SD] = true;
            if (cudaMemcpyAsync(ctx->fp64_sd_rows_buf.d_buf.ptr, ctx->fp64_sd_rows_buf.h_pinned,
                                (size_t)total_fp64_sd_rows * sizeof(FlockFp64SlotDotRow),
                                cudaMemcpyHostToDevice, strm) != cudaSuccess ||
                cudaMemcpyAsync(ctx->fp64_sd_chunks_buf.d_buf.ptr, ctx->fp64_sd_chunks_buf.h_pinned,
                                (size_t)total_fp64_sd_chunks * sizeof(FlockFp64SlotDotChunk),
                                cudaMemcpyHostToDevice, strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading Fp64SlotDot inputs");
            }
            for (const auto& sj : fp64_sd_jobs) {
                F128* a_slot = nullptr;
                F128* b_slot = nullptr;
                resolve_ab_slots(sj.t, sj.dense_word_start, a_slot, b_slot);
                GpackProfRecord* prec = begin_native_prof(sj.t, 6u, sj.n_t, sj.used_cols, S_SD, strm);
                cudaError_t le = launch_fp64_slot_dot_gpu_pack_dense(
                    ctx->fp64_sd_rows_buf.d_buf.ptr + sj.row_off,
                    ctx->fp64_sd_chunks_buf.d_buf.ptr + sj.chunk_off,
                    sj.n_t,
                    d_q.ptr + sj.dense_word_start,
                    a_slot,
                    b_slot,
                    strm);
                if (prec) cudaEventRecord(prec->ev_stop, strm);
                if (le != cudaSuccess) {
                    sync_and_cleanup_on_err();
                    return fail_with(FLOCK_CUDA_ERR_CUDA, cudaGetErrorString(le));
                }
                if (precompute_full_ab) pre_full_ready[sj.t] = 1u;
            }
            if (cudaEventRecord(ctx->pack_done_ev[S_SD], strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaEventRecord failed on sd stream");
            }
        }

        // Primary compute stream (`ctx->stream`): Fp64Ext2Mul (launched immediately at t~0ms)
        if (total_fp64_ext2_mul_rows > 0) {
            if (int rc = ctx->fp64_ext2_mul_buf.ensure(ctx->alloc, total_fp64_ext2_mul_rows)) {
                sync_and_cleanup_on_err();
                return fail_with(rc, "OOM allocating Fp64Ext2Mul staging");
            }
            for (const auto& mj : fp64_ext2_mul_jobs) {
                std::memcpy(ctx->fp64_ext2_mul_buf.h_pinned + mj.in_off, table_inputs[mj.t].data,
                            (size_t)mj.n_t * sizeof(FlockFp64Ext2MulInput));
            }
            if (cudaMemcpyAsync(ctx->fp64_ext2_mul_buf.d_buf.ptr, ctx->fp64_ext2_mul_buf.h_pinned,
                                (size_t)total_fp64_ext2_mul_rows * sizeof(FlockFp64Ext2MulInput),
                                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading Fp64Ext2Mul inputs");
            }
            for (const auto& mj : fp64_ext2_mul_jobs) {
                F128* a_slot = nullptr;
                F128* b_slot = nullptr;
                resolve_ab_slots(mj.t, mj.dense_word_start, a_slot, b_slot);
                GpackProfRecord* prec = begin_native_prof(mj.t, 5u, mj.n_t, mj.used_cols, -1, ctx->stream);
                cudaError_t le = launch_fp64_ext2_mul_gpu_pack_dense(
                    ctx->fp64_ext2_mul_buf.d_buf.ptr + mj.in_off,
                    mj.n_t, mj.used_cols,
                    d_q.ptr + mj.dense_word_start, a_slot, b_slot, ctx->stream);
                if (prec) cudaEventRecord(prec->ev_stop, ctx->stream);
                if (le != cudaSuccess) {
                    sync_and_cleanup_on_err();
                    return fail_with(FLOCK_CUDA_ERR_CUDA, cudaGetErrorString(le));
                }
                if (precompute_full_ab) pre_full_ready[mj.t] = 1u;
            }
        }

        // Stream 5: Fp64Mul2 (dedicated stream)
        if (total_fp64_mul2_rows > 0) {
            constexpr int S_MUL2 = 5;
            cudaStream_t strm = ctx->pack_streams[S_MUL2];
            if (int rc = ctx->fp64_mul2_buf.ensure(ctx->alloc, total_fp64_mul2_rows)) {
                sync_and_cleanup_on_err();
                return fail_with(rc, "OOM allocating Fp64Mul2 staging");
            }
            for (const auto& mj : fp64_mul2_jobs) {
                std::memcpy(ctx->fp64_mul2_buf.h_pinned + mj.in_off, table_inputs[mj.t].data,
                            (size_t)mj.n_t * sizeof(FlockFp64Mul2Input));
            }
            pack_stream_used[S_MUL2] = true;
            if (cudaMemcpyAsync(ctx->fp64_mul2_buf.d_buf.ptr, ctx->fp64_mul2_buf.h_pinned,
                                (size_t)total_fp64_mul2_rows * sizeof(FlockFp64Mul2Input),
                                cudaMemcpyHostToDevice, strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading Fp64Mul2 inputs");
            }
            for (const auto& mj : fp64_mul2_jobs) {
                F128* a_slot = nullptr;
                F128* b_slot = nullptr;
                resolve_ab_slots(mj.t, mj.dense_word_start, a_slot, b_slot);
                GpackProfRecord* prec = begin_native_prof(mj.t, 4u, mj.n_t, mj.used_cols, S_MUL2, strm);
                cudaError_t le = launch_fp64_mul2_gpu_pack_dense(
                    ctx->fp64_mul2_buf.d_buf.ptr + mj.in_off,
                    mj.n_t, mj.used_cols,
                    d_q.ptr + mj.dense_word_start, a_slot, b_slot, strm);
                if (prec) cudaEventRecord(prec->ev_stop, strm);
                if (le != cudaSuccess) {
                    sync_and_cleanup_on_err();
                    return fail_with(FLOCK_CUDA_ERR_CUDA, cudaGetErrorString(le));
                }
                if (precompute_full_ab) pre_full_ready[mj.t] = 1u;
            }
            if (cudaEventRecord(ctx->pack_done_ev[S_MUL2], strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaEventRecord failed on fp64_mul2 stream");
            }
        }

        // Stream 6: Fp64PseudoMersenneMul (dedicated stream, concurrent with Fp64Mul2)
        if (total_fp64_mul_rows > 0) {
            constexpr int S_MUL = 6;
            cudaStream_t strm = ctx->pack_streams[S_MUL];
            if (int rc = ctx->fp64_mul_buf.ensure(ctx->alloc, total_fp64_mul_rows)) {
                sync_and_cleanup_on_err();
                return fail_with(rc, "OOM allocating Fp64Mul staging");
            }
            for (const auto& mj : fp64_mul_jobs) {
                std::memcpy(ctx->fp64_mul_buf.h_pinned + mj.in_off, table_inputs[mj.t].data,
                            (size_t)mj.n_t * sizeof(FlockFp64MulInput));
            }
            pack_stream_used[S_MUL] = true;
            if (cudaMemcpyAsync(ctx->fp64_mul_buf.d_buf.ptr, ctx->fp64_mul_buf.h_pinned,
                                (size_t)total_fp64_mul_rows * sizeof(FlockFp64MulInput),
                                cudaMemcpyHostToDevice, strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading Fp64Mul inputs");
            }
            for (const auto& mj : fp64_mul_jobs) {
                F128* a_slot = nullptr;
                F128* b_slot = nullptr;
                resolve_ab_slots(mj.t, mj.dense_word_start, a_slot, b_slot);
                GpackProfRecord* prec = begin_native_prof(mj.t, 3u, mj.n_t, mj.used_cols, S_MUL, strm);
                cudaError_t le = launch_fp64_mul_gpu_pack_dense(
                    ctx->fp64_mul_buf.d_buf.ptr + mj.in_off,
                    mj.n_t, mj.used_cols,
                    d_q.ptr + mj.dense_word_start, a_slot, b_slot, strm);
                if (prec) cudaEventRecord(prec->ev_stop, strm);
                if (le != cudaSuccess) {
                    sync_and_cleanup_on_err();
                    return fail_with(FLOCK_CUDA_ERR_CUDA, cudaGetErrorString(le));
                }
                if (precompute_full_ab) pre_full_ready[mj.t] = 1u;
            }
            if (cudaEventRecord(ctx->pack_done_ev[S_MUL], strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaEventRecord failed on fp64_mul stream");
            }
        }

        // Stream 7: Fp64Ext2SlotDot
        if (total_fp64_e2sd_rows > 0) {
            constexpr int S_E2SD = 7;
            cudaStream_t strm = ctx->pack_streams[S_E2SD];
            if (int rc = ctx->fp64_e2sd_rows_buf.ensure(ctx->alloc, total_fp64_e2sd_rows)) {
                sync_and_cleanup_on_err();
                return fail_with(rc, "OOM allocating Fp64Ext2SlotDot row staging");
            }
            if (int rc = ctx->fp64_e2sd_wchunks_buf.ensure(ctx->alloc, total_fp64_e2sd_wchunks)) {
                sync_and_cleanup_on_err();
                return fail_with(rc, "OOM allocating Fp64Ext2SlotDot w_chunk staging");
            }
            if (int rc = ctx->fp64_e2sd_xchunks_buf.ensure(ctx->alloc, total_fp64_e2sd_xchunks)) {
                sync_and_cleanup_on_err();
                return fail_with(rc, "OOM allocating Fp64Ext2SlotDot x_chunk staging");
            }
            for (const auto& ej : fp64_e2sd_jobs) {
                const auto* desc = reinterpret_cast<const FlockFp64Ext2SlotDotInput*>(table_inputs[ej.t].data);
                for (uint64_t r = 0; r < ej.n_t; ++r) {
                    if (desc->rows[r].w_chunk_idx >= desc->num_w_chunks ||
                        desc->rows[r].x_chunk_idx >= desc->num_x_chunks) {
                        sync_and_cleanup_on_err();
                        return fail_with(FLOCK_CUDA_ERR_INVALID_ARG,
                                         "FLOCK_PACK_FP64_EXT2_SLOT_DOT_GPU chunk index out of bounds");
                    }
                }
                std::memcpy(ctx->fp64_e2sd_rows_buf.h_pinned + ej.row_off, desc->rows,
                            (size_t)ej.n_t * sizeof(FlockFp64Ext2SlotDotRow));
                std::memcpy(ctx->fp64_e2sd_wchunks_buf.h_pinned + ej.wchunk_off, desc->w_chunks,
                            (size_t)ej.num_wchunks * sizeof(FlockFp64Ext2SlotDotWChunk));
                std::memcpy(ctx->fp64_e2sd_xchunks_buf.h_pinned + ej.xchunk_off, desc->x_chunks,
                            (size_t)ej.num_xchunks * sizeof(FlockFp64Ext2SlotDotXChunk));
            }
            pack_stream_used[S_E2SD] = true;
            if (cudaMemcpyAsync(ctx->fp64_e2sd_rows_buf.d_buf.ptr, ctx->fp64_e2sd_rows_buf.h_pinned,
                                (size_t)total_fp64_e2sd_rows * sizeof(FlockFp64Ext2SlotDotRow),
                                cudaMemcpyHostToDevice, strm) != cudaSuccess ||
                cudaMemcpyAsync(ctx->fp64_e2sd_wchunks_buf.d_buf.ptr, ctx->fp64_e2sd_wchunks_buf.h_pinned,
                                (size_t)total_fp64_e2sd_wchunks * sizeof(FlockFp64Ext2SlotDotWChunk),
                                cudaMemcpyHostToDevice, strm) != cudaSuccess ||
                cudaMemcpyAsync(ctx->fp64_e2sd_xchunks_buf.d_buf.ptr, ctx->fp64_e2sd_xchunks_buf.h_pinned,
                                (size_t)total_fp64_e2sd_xchunks * sizeof(FlockFp64Ext2SlotDotXChunk),
                                cudaMemcpyHostToDevice, strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading Fp64Ext2SlotDot inputs");
            }
            for (const auto& ej : fp64_e2sd_jobs) {
                F128* a_slot = nullptr;
                F128* b_slot = nullptr;
                resolve_ab_slots(ej.t, ej.dense_word_start, a_slot, b_slot);
                GpackProfRecord* prec = begin_native_prof(ej.t, 7u, ej.n_t, ej.used_cols, S_E2SD, strm);
                cudaError_t le = launch_fp64_ext2_slot_dot_gpu_pack_dense(
                    ctx->fp64_e2sd_rows_buf.d_buf.ptr + ej.row_off,
                    ctx->fp64_e2sd_wchunks_buf.d_buf.ptr + ej.wchunk_off,
                    ctx->fp64_e2sd_xchunks_buf.d_buf.ptr + ej.xchunk_off,
                    ej.n_t,
                    d_q.ptr + ej.dense_word_start,
                    a_slot,
                    b_slot,
                    strm);
                if (prec) cudaEventRecord(prec->ev_stop, strm);
                if (le != cudaSuccess) {
                    sync_and_cleanup_on_err();
                    return fail_with(FLOCK_CUDA_ERR_CUDA, cudaGetErrorString(le));
                }
                if (precompute_full_ab) pre_full_ready[ej.t] = 1u;
            }
            if (cudaEventRecord(ctx->pack_done_ev[S_E2SD], strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaEventRecord failed on e2sd stream");
            }
        }

        // Stream 8: BLAKE3
        if (total_b3_rows > 0) {
            constexpr int S_B3 = 8;
            cudaStream_t strm = ctx->pack_streams[S_B3];
            if (ctx->pinned_b3_cap < total_b3_rows) {
                if (ctx->h_pinned_b3) {
                    cudaFreeHost(ctx->h_pinned_b3);
                    ctx->h_pinned_b3 = nullptr;
                    ctx->pinned_b3_cap = 0;
                }
                if (cudaHostAlloc(&ctx->h_pinned_b3,
                                  (size_t)total_b3_rows * sizeof(FlockBlake3Input),
                                  cudaHostAllocWriteCombined) != cudaSuccess) {
                    sync_and_cleanup_on_err();
                    return fail_with(FLOCK_CUDA_ERR_OOM, "cudaHostAlloc failed for h_pinned_b3");
                }
                ctx->pinned_b3_cap = total_b3_rows;
            }
            if (ctx->d_b3_in_cap < total_b3_rows) {
                ctx->d_b3_in.reset();
                ctx->d_b3_in_cap = 0;
                if (int rc = ctx->d_b3_in.allocate(ctx->alloc, total_b3_rows)) {
                    sync_and_cleanup_on_err();
                    return fail_with(rc, "GPU OOM allocating d_b3_in");
                }
                ctx->d_b3_in_cap = total_b3_rows;
            }
            for (const auto& bj : b3_jobs) {
                const auto& ti = table_inputs[bj.t];
                std::memcpy(ctx->h_pinned_b3 + bj.in_off,
                            ti.data,
                            (size_t)bj.n_t * sizeof(FlockBlake3Input));
            }
            pack_stream_used[S_B3] = true;
            if (cudaMemcpyAsync(ctx->d_b3_in.ptr, ctx->h_pinned_b3,
                                (size_t)total_b3_rows * sizeof(FlockBlake3Input),
                                cudaMemcpyHostToDevice, strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading pinned BLAKE3 inputs");
            }
            for (const auto& bj : b3_jobs) {
                F128* a_slot = nullptr;
                F128* b_slot = nullptr;
                resolve_ab_slots(bj.t, bj.dense_word_start, a_slot, b_slot);
                GpackProfRecord* prec = begin_native_prof(bj.t, 1u, bj.n_t, bj.used_cols, S_B3, strm);
                cudaError_t le = launch_blake3_gpu_pack_dense(
                    ctx->d_b3_in.ptr + bj.in_off,
                    bj.n_t,
                    bj.used_cols,
                    d_q.ptr + bj.dense_word_start,
                    a_slot,
                    b_slot,
                    strm);
                if (prec) cudaEventRecord(prec->ev_stop, strm);
                if (le != cudaSuccess) {
                    sync_and_cleanup_on_err();
                    return fail_with(FLOCK_CUDA_ERR_CUDA, cudaGetErrorString(le));
                }
                if (precompute_full_ab) pre_full_ready[bj.t] = 1u;
            }
            if (cudaEventRecord(ctx->pack_done_ev[S_B3], strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaEventRecord failed on b3 stream");
            }
        }

        // Stream 9: KeccakF1600
        if (total_kec_rows > 0) {
            constexpr int S_KEC = 9;
            cudaStream_t strm = ctx->pack_streams[S_KEC];
            if (ctx->pinned_keccak_cap < total_kec_rows) {
                if (ctx->h_pinned_keccak) {
                    cudaFreeHost(ctx->h_pinned_keccak);
                    ctx->h_pinned_keccak = nullptr;
                    ctx->pinned_keccak_cap = 0;
                }
                if (cudaHostAlloc(&ctx->h_pinned_keccak,
                                  (size_t)total_kec_rows * sizeof(FlockKeccakInput),
                                  cudaHostAllocWriteCombined) != cudaSuccess) {
                    sync_and_cleanup_on_err();
                    return fail_with(FLOCK_CUDA_ERR_OOM, "cudaHostAlloc failed for h_pinned_keccak");
                }
                ctx->pinned_keccak_cap = total_kec_rows;
            }
            if (ctx->d_keccak_in_cap < total_kec_rows) {
                ctx->d_keccak_in.reset();
                ctx->d_keccak_in_cap = 0;
                if (int rc = ctx->d_keccak_in.allocate(ctx->alloc, total_kec_rows)) {
                    sync_and_cleanup_on_err();
                    return fail_with(rc, "GPU OOM allocating d_keccak_in");
                }
                ctx->d_keccak_in_cap = total_kec_rows;
            }
            for (const auto& kj : kec_jobs) {
                const auto& ti = table_inputs[kj.t];
                std::memcpy(ctx->h_pinned_keccak + kj.in_off,
                            ti.data,
                            (size_t)kj.n_t * sizeof(FlockKeccakInput));
            }
            pack_stream_used[S_KEC] = true;
            if (cudaMemcpyAsync(ctx->d_keccak_in.ptr, ctx->h_pinned_keccak,
                                (size_t)total_kec_rows * sizeof(FlockKeccakInput),
                                cudaMemcpyHostToDevice, strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading pinned Keccak inputs");
            }
            for (const auto& kj : kec_jobs) {
                F128* a_slot = nullptr;
                F128* b_slot = nullptr;
                resolve_ab_slots(kj.t, kj.dense_word_start, a_slot, b_slot);
                GpackProfRecord* prec = begin_native_prof(kj.t, 2u, kj.n_t, kj.used_cols, S_KEC, strm);
                cudaError_t le = launch_keccak_gpu_pack_dense(
                    ctx->d_keccak_in.ptr + kj.in_off,
                    kj.n_t,
                    kj.used_cols,
                    d_q.ptr + kj.dense_word_start,
                    a_slot,
                    b_slot,
                    strm);
                if (prec) cudaEventRecord(prec->ev_stop, strm);
                if (le != cudaSuccess) {
                    sync_and_cleanup_on_err();
                    return fail_with(FLOCK_CUDA_ERR_CUDA, cudaGetErrorString(le));
                }
                if (precompute_full_ab) pre_full_ready[kj.t] = 1u;
            }
            if (cudaEventRecord(ctx->pack_done_ev[S_KEC], strm) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaEventRecord failed on keccak stream");
            }
        }

        // 2b. Stage and launch GateProgram streams (`pack_streams[0..NS-1]`) overlapped
        //     with all active native packers.
        std::vector<const void*> gpu_pinned_src(num_tables, nullptr);
        if (total_in_u32s > 0) {
            const size_t need_bytes = (size_t)total_in_u32s * sizeof(uint32_t);
            const uintptr_t pin_lo = reinterpret_cast<uintptr_t>(ctx->h_pinned_pack);
            const uintptr_t pin_hi = pin_lo + ctx->pinned_pack_bytes;
            bool all_zero_copy = (ctx->h_pinned_pack != nullptr && ctx->pinned_pack_bytes >= need_bytes);
            if (all_zero_copy) {
                for (const auto& j : gpu_jobs) {
                    const auto& ti = table_inputs[j.t];
                    const uintptr_t p = reinterpret_cast<uintptr_t>(ti.data);
                    const size_t bytes = (size_t)ti.len * sizeof(uint32_t);
                    if (p < pin_lo || p + bytes > pin_hi) {
                        all_zero_copy = false;
                        break;
                    }
                    gpu_pinned_src[j.t] = ti.data;
                }
            }
            if (!all_zero_copy) {
                if (ctx->pinned_pack_bytes < need_bytes) {
                    if (ctx->h_pinned_pack) {
                        cudaFreeHost(ctx->h_pinned_pack);
                        ctx->h_pinned_pack = nullptr;
                        ctx->pinned_pack_bytes = 0;
                    }
                    if (cudaHostAlloc(&ctx->h_pinned_pack, need_bytes, cudaHostAllocDefault) != cudaSuccess) {
                        sync_and_cleanup_on_err();
                        return fail_with(FLOCK_CUDA_ERR_OOM, "cudaHostAlloc failed for h_pinned_pack");
                    }
                    ctx->pinned_pack_bytes = need_bytes;
                }
                for (const auto& j : gpu_jobs) {
                    const auto& ti = table_inputs[j.t];
                    uint8_t* dst = ctx->h_pinned_pack + gpu_in_off[j.t] * sizeof(uint32_t);
                    std::memcpy(dst, ti.data, (size_t)ti.len * sizeof(uint32_t));
                    gpu_pinned_src[j.t] = dst;
                }
            }
            if (int rc = d_pack_in_all.allocate(ctx->alloc, total_in_u32s)) {
                sync_and_cleanup_on_err();
                return fail_with(rc, "GPU OOM allocating d_pack_in_all");
            }
        }
        if (total_spill_u32s > 0) {
            if (int rc = d_reg_spill_all.allocate(ctx->alloc, total_spill_u32s)) {
                sync_and_cleanup_on_err();
                return fail_with(rc, "GPU OOM allocating d_reg_spill_all");
            }
        }

        auto launch_gate_job = [&](int s, uint32_t t, uint32_t* spill_ptr, uint64_t spill_u32s) -> int32_t {
            const auto& prog = ctx->pack_progs[t];
            const auto& ti = table_inputs[t];
            uint32_t* d_in_t = d_pack_in_all.ptr + gpu_in_off[t];
            if (cudaMemcpyAsync(d_in_t, gpu_pinned_src[t], (size_t)ti.len * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, ctx->pack_streams[s]) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading table pack inputs");
            }
            F128* a_slot = nullptr;
            F128* b_slot = nullptr;
            resolve_ab_slots(t, prog.dense_word_start, a_slot, b_slot);
            GpackProfRecord* prec = nullptr;
            if (gpack_profile) {
                const uint64_t avail_b = (spill_u32s > 0)
                    ? (spill_u32s * sizeof(uint32_t))
                    : (512ull << 20);
                GpackProfRecord r{};
                r.t = t;
                r.stream_idx = s;
                r.kind = 0u;
                r.n_t = prog.n_t;
                r.gates_len = prog.gates_len;
                r.num_regs = (prog.num_subblocks > 0u) ? prog.max_sb_regs : prog.num_regs;
                r.plan = flock_union::choose_gpu_pack_plan_for_prog(
                    prog, ctx->max_smem_optin, ctx->sm_count, ctx->l2_bytes,
                    (a_slot != nullptr && b_slot != nullptr), avail_b);
                cudaEventCreate(&r.ev_start);
                cudaEventCreate(&r.ev_stop);
                gpack_prof_recs.push_back(r);
                prec = &gpack_prof_recs.back();
                cudaEventRecord(prec->ev_start, ctx->pack_streams[s]);
            }
            cudaError_t le = flock_union::launch_gpu_pack_gate_program(
                prog,
                d_in_t,
                d_q.ptr,
                a_slot,
                b_slot,
                spill_ptr,
                spill_u32s,
                ctx->max_smem_optin,
                ctx->sm_count,
                ctx->l2_bytes,
                ctx->pack_streams[s]);
            if (prec) {
                cudaEventRecord(prec->ev_stop, ctx->pack_streams[s]);
            }
            if (le != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, cudaGetErrorString(le));
            }
            if (precompute_full_ab) {
                pre_full_ready[t] = 1u;
            }
            return FLOCK_CUDA_OK;
        };

        for (int s = 0; s < NS; ++s) {
            if (!hybrid_stream_jobs[s].empty()) {
                uint32_t* spill_ptr = (stream_spill_u32s[s] > 0)
                    ? (d_reg_spill_all.ptr + stream_spill_off[s])
                    : nullptr;
                for (uint32_t t : hybrid_stream_jobs[s]) {
                    pack_stream_used[s] = true;
                    if (int rc = launch_gate_job(s, t, spill_ptr, stream_spill_u32s[s])) {
                        return rc;
                    }
                }
            }
            if (!smem_stream_jobs[s].empty()) {
                for (uint32_t t : smem_stream_jobs[s]) {
                    pack_stream_used[s] = true;
                    if (int rc = launch_gate_job(s, t, nullptr, 0ull)) {
                        return rc;
                    }
                }
            }
            if (pack_stream_used[s]) {
                if (cudaEventRecord(ctx->pack_done_ev[s], ctx->pack_streams[s]) != cudaSuccess) {
                    sync_and_cleanup_on_err();
                    return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaEventRecord failed on gate pack_stream");
                }
            }
        }

        // 3. Upload HOST_WORDS tables (z, and precomputed a, b) on copy_stream overlapped with GPU pack.
        bool any_host_upload = copy_stream_used;
        for (uint32_t t = 0; t < num_tables; ++t) {
            const auto& ti = table_inputs[t];
            if (ti.mode != FLOCK_PACK_HOST_WORDS || ti.len == 0) continue;
            any_host_upload = true;
            if (cudaMemcpyAsync(d_q.ptr + ti.dense_word_start, ti.data, (size_t)ti.len * sizeof(F128),
                                cudaMemcpyHostToDevice, ctx->copy_stream) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading host table z words");
            }
            if (ti.a_data && ti.b_data) {
                if (precompute_full_ab) {
                    if (cudaMemcpyAsync(d_a_pre.ptr + ti.dense_word_start, ti.a_data, (size_t)ti.len * sizeof(F128),
                                        cudaMemcpyHostToDevice, ctx->copy_stream) != cudaSuccess ||
                        cudaMemcpyAsync(d_b_pre.ptr + ti.dense_word_start, ti.b_data, (size_t)ti.len * sizeof(F128),
                                        cudaMemcpyHostToDevice, ctx->copy_stream) != cudaSuccess) {
                        sync_and_cleanup_on_err();
                        return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading host table a/b words");
                    }
                    pre_full_ready[t] = 1u;
                } else if (use_table_pre && d_a_table_pre[t] && d_b_table_pre[t]) {
                    if (cudaMemcpyAsync(const_cast<F128*>(d_a_table_pre[t]), ti.a_data, (size_t)ti.len * sizeof(F128),
                                        cudaMemcpyHostToDevice, ctx->copy_stream) != cudaSuccess ||
                        cudaMemcpyAsync(const_cast<F128*>(d_b_table_pre[t]), ti.b_data, (size_t)ti.len * sizeof(F128),
                                        cudaMemcpyHostToDevice, ctx->copy_stream) != cudaSuccess) {
                        sync_and_cleanup_on_err();
                        return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading compact host a/b words");
                    }
                }
            }
        }
        if (any_host_upload) {
            if (cudaEventRecord(ctx->upload_done, ctx->copy_stream) != cudaSuccess ||
                cudaStreamWaitEvent(ctx->stream, ctx->upload_done, 0) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "failed to sync host table uploads into compute stream");
            }
        }
        for (int s = 0; s < TOTAL_PACK_NS; ++s) {
            if (!pack_stream_used[s]) continue;
            if (cudaStreamWaitEvent(ctx->stream, ctx->pack_done_ev[s], 0) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "failed to sync pack_stream into compute stream");
            }
        }
        // Wait for all GPU pack + native pack + host upload streams before releasing
        // temporary buffers and recording accurate `out->gpu_pack_ns`.
        if (total_in_u32s > 0 || total_spill_u32s > 0 || total_b3_rows > 0 || total_kec_rows > 0 ||
            total_fp64_mul_rows > 0 || total_fp64_mul2_rows > 0 || total_fp64_ext2_mul_rows > 0 ||
            total_fp64_sd_rows > 0 || total_fp64_e2sd_rows > 0 || any_host_upload) {
            if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
                sync_and_cleanup_on_err();
                return fail_with(FLOCK_CUDA_ERR_CUDA, "CUDA sync failed after multi-stream GPU pack");
            }
        }
        if (gpack_profile && !gpack_prof_recs.empty()) {
            double sum_ms = 0.0;
            std::fprintf(stderr, "[FLOCK_GPACK_PROFILE] sm_count=%d max_smem=%d l2=%.1fMiB full_ab=%d\n",
                         ctx->sm_count, ctx->max_smem_optin, (double)ctx->l2_bytes / (1024.0 * 1024.0),
                         precompute_full_ab ? 1 : 0);
            for (const auto& rec : gpack_prof_recs) {
                float ms = 0.0f;
                if (rec.ev_start && rec.ev_stop) {
                    cudaEventElapsedTime(&ms, rec.ev_start, rec.ev_stop);
                }
                sum_ms += (double)ms;
                if (rec.kind == 1u) {
                    std::fprintf(stderr, "  t=%02u s=%2d mode=Blake3Gpu        n_t=%7u kernel_ms=%7.2f\n",
                                 rec.t, rec.stream_idx, rec.n_t, (double)ms);
                } else if (rec.kind == 2u) {
                    std::fprintf(stderr, "  t=%02u s=%2d mode=KeccakGpu        n_t=%7u kernel_ms=%7.2f\n",
                                 rec.t, rec.stream_idx, rec.n_t, (double)ms);
                } else if (rec.kind == 3u) {
                    std::fprintf(stderr, "  t=%02u s=%2d mode=Fp64MulGpu       n_t=%7u kernel_ms=%7.2f\n",
                                 rec.t, rec.stream_idx, rec.n_t, (double)ms);
                } else if (rec.kind == 4u) {
                    std::fprintf(stderr, "  t=%02u s=%2d mode=Fp64Mul2Gpu      n_t=%7u kernel_ms=%7.2f\n",
                                 rec.t, rec.stream_idx, rec.n_t, (double)ms);
                } else if (rec.kind == 5u) {
                    std::fprintf(stderr, "  t=%02u s=%2d mode=Fp64Ext2MulGpu   n_t=%7u kernel_ms=%7.2f\n",
                                 rec.t, rec.stream_idx, rec.n_t, (double)ms);
                } else if (rec.kind == 6u) {
                    std::fprintf(stderr, "  t=%02u s=%2d mode=Fp64SlotDotGpu   n_t=%7u kernel_ms=%7.2f\n",
                                 rec.t, rec.stream_idx, rec.n_t, (double)ms);
                } else if (rec.kind == 7u) {
                    std::fprintf(stderr, "  t=%02u s=%2d mode=Fp64Ext2SlotDot  n_t=%7u kernel_ms=%7.2f\n",
                                 rec.t, rec.stream_idx, rec.n_t, (double)ms);
                } else {
                    const double spill_mib =
                        (double)rec.plan.total_scratch_u32s * 4.0 / (1024.0 * 1024.0);
                    std::fprintf(stderr,
                                 "  t=%02u s=%2d mode=%-9s sb=%3u bps=%u n_t=%7u gates=%6u regs=%5u smem_r=%5u cold_r=%5u grid=%4u/%-4u spill=%6.1fMiB kernel_ms=%7.2f\n",
                                 rec.t, rec.stream_idx, flock_union::gpack_mode_name(rec.plan.mode),
                                 rec.plan.num_subblocks, rec.plan.target_bps,
                                 rec.n_t, rec.gates_len, rec.num_regs,
                                 rec.plan.smem_regs, rec.plan.cold_regs,
                                 rec.plan.grid, rec.plan.total_tiles,
                                 spill_mib, (double)ms);
                }
            }
            const double wall_ms = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t_total_start).count() * 1e-6;
            std::fprintf(stderr, "  [FLOCK_GPACK_PROFILE] sum_kernel_ms=%.2f wall_ms=%.2f\n", sum_ms, wall_ms);
            destroy_prof_events();
        }
    }
    {
        auto t_gpu_pack_end = std::chrono::steady_clock::now();
        out->gpu_pack_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            t_gpu_pack_end - t_total_start).count();
    }

    return prove_union_with_d_q(
        ctx, d_q, q_len, public_words, num_public_words, t_total_start, out,
        precompute_full_ab ? &d_a_pre : nullptr,
        precompute_full_ab ? &d_b_pre : nullptr,
        precompute_full_ab ? q_len : 0ull,
        precompute_full_ab ? pre_full_ready.data() : nullptr,
        use_table_pre ? &d_host_a_all : nullptr,
        use_table_pre ? &d_host_b_all : nullptr,
        use_table_pre ? d_a_table_pre.data() : nullptr,
        use_table_pre ? d_b_table_pre.data() : nullptr,
        &pub_dig_task);
}

int32_t flock_cuda_prove_union_circuit(
    FlockUnionGpuContext* ctx,
    const FlockQInput* q_in,
    const FlockF128* public_words,
    uint64_t num_public_words,
    FlockUnionProofOutput* out)
{
    if (!ctx || !q_in || !out) {
        if (out) {
            std::memset(out, 0, sizeof(*out));
            write_err(out->error_msg, FLOCK_ERR_MSG_LEN, "null ctx, q_in, or out");
        }
        return FLOCK_CUDA_ERR_NULL_PTR;
    }
    std::memset(out, 0, sizeof(*out));

    if (ctx->device_id >= 0) {
        cudaError_t se = cudaSetDevice(ctx->device_id);
        if (se != cudaSuccess) {
            out->cuda_error = (int32_t)se;
            write_err(out->error_msg, FLOCK_ERR_MSG_LEN, cudaGetErrorString(se));
            return FLOCK_CUDA_ERR_CUDA;
        }
    }
    if (num_public_words != ctx->wiring.num_public_words) {
        write_err(out->error_msg, FLOCK_ERR_MSG_LEN, "num_public_words does not match circuit");
        return FLOCK_CUDA_ERR_INVALID_ARG;
    }
    if (!q_in->q_host && !q_in->q_chunk_cb) {
        write_err(out->error_msg, FLOCK_ERR_MSG_LEN, "FlockQInput must supply q_host or q_chunk_cb");
        return FLOCK_CUDA_ERR_NULL_PTR;
    }

    auto t_total_start = std::chrono::steady_clock::now();
    ctx->arena.reset_peak_to_current();

    auto fail_with = [&](int32_t code, const char* msg) -> int32_t {
        cudaError_t le = cudaGetLastError();
        out->cuda_error = (int32_t)le;
        out->peak_vram_bytes = ctx->arena.get_peak_bytes();
        write_err(out->error_msg, FLOCK_ERR_MSG_LEN, msg);
        return code;
    };

    // ---- 0. Upload dense q (resident across Phases 1..4) and public words ----
    uint32_t k0 = ctx->pcs.initial_k;
    uint32_t c0 = ctx->pcs.initial_log_msg_cols;
    uint32_t num_lanes = (ctx->pcs.num_lanes == 0) ? (1u << k0) : ctx->pcs.num_lanes;
    uint64_t lane_words = 1ull << c0;
    uint64_t total_q_alloc = std::max<uint64_t>(ctx->committed_words, (uint64_t)num_lanes * lane_words);
    if (q_in->q_len > total_q_alloc) {
        return fail_with(FLOCK_CUDA_ERR_INVALID_ARG, "q_len exceeds committed_words capacity");
    }

    flock_union::DevBuf<F128> d_q(ctx->alloc);
    if (int rc = d_q.allocate(ctx->alloc, total_q_alloc)) {
        return fail_with(rc, "GPU OOM allocating d_q");
    }
    if (total_q_alloc > q_in->q_len) {
        if (cudaMemsetAsync(d_q.ptr + q_in->q_len, 0, (total_q_alloc - q_in->q_len) * sizeof(F128), ctx->stream) != cudaSuccess) {
            return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemsetAsync failed on d_q tail");
        }
    }

    if (q_in->q_host) {
        if (cudaMemcpyAsync(d_q.ptr, q_in->q_host, (size_t)q_in->q_len * sizeof(F128), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed uploading q_host");
        }
        cudaStreamSynchronize(ctx->stream);
    } else if (q_in->q_len > 0) {
        const uint64_t chunk_words = std::min<uint64_t>(1ull << 22, q_in->q_len); // 64 MiB per buffer
        if (ctx->pinned_q_cap < chunk_words) {
            for (int i = 0; i < 2; i++) {
                if (ctx->h_pinned_q[i]) {
                    cudaFreeHost(ctx->h_pinned_q[i]);
                    ctx->h_pinned_q[i] = nullptr;
                }
            }
            ctx->pinned_q_cap = 0;
            if (cudaHostAlloc(&ctx->h_pinned_q[0], (size_t)chunk_words * sizeof(FlockF128), cudaHostAllocWriteCombined) != cudaSuccess ||
                cudaHostAlloc(&ctx->h_pinned_q[1], (size_t)chunk_words * sizeof(FlockF128), cudaHostAllocWriteCombined) != cudaSuccess) {
                for (int i = 0; i < 2; i++) {
                    if (ctx->h_pinned_q[i]) {
                        cudaFreeHost(ctx->h_pinned_q[i]);
                        ctx->h_pinned_q[i] = nullptr;
                    }
                }
                return fail_with(FLOCK_CUDA_ERR_OOM, "cudaHostAlloc failed for double-buffered q_chunk_cb staging");
            }
            ctx->pinned_q_cap = chunk_words;
        }
        uint64_t chunk_idx = 0;
        for (uint64_t off = 0; off < q_in->q_len; off += chunk_words, chunk_idx++) {
            int slot = (int)(chunk_idx & 1ull);
            if (chunk_idx >= 2ull) {
                if (cudaEventSynchronize(ctx->chunk_done[slot]) != cudaSuccess) {
                    return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaEventSynchronize failed on q_chunk_cb slot");
                }
            }
            uint64_t cnt = std::min<uint64_t>(chunk_words, q_in->q_len - off);
            int32_t cb_rc = q_in->q_chunk_cb(q_in->q_cb_user_data, off, cnt, ctx->h_pinned_q[slot]);
            if (cb_rc != 0) {
                cudaStreamSynchronize(ctx->copy_stream);
                return fail_with(FLOCK_CUDA_ERR_CALLBACK_FAILED, "q_chunk_cb returned non-zero");
            }
            if (cudaMemcpyAsync(d_q.ptr + off, ctx->h_pinned_q[slot], (size_t)cnt * sizeof(F128),
                                cudaMemcpyHostToDevice, ctx->copy_stream) != cudaSuccess ||
                cudaEventRecord(ctx->chunk_done[slot], ctx->copy_stream) != cudaSuccess) {
                return fail_with(FLOCK_CUDA_ERR_CUDA, "cudaMemcpyAsync failed during chunked q upload");
            }
        }
        if (cudaEventRecord(ctx->upload_done, ctx->copy_stream) != cudaSuccess ||
            cudaStreamWaitEvent(ctx->stream, ctx->upload_done, 0) != cudaSuccess) {
            return fail_with(FLOCK_CUDA_ERR_CUDA, "failed to sync copy_stream into compute stream");
        }
    }

    return prove_union_with_d_q(ctx, d_q, q_in->q_len, public_words, num_public_words, t_total_start, out);
}

void flock_cuda_free_union_proof(FlockUnionProofOutput* out) {
    if (!out) return;
    if (out->data) {
        std::free(out->data);
        out->data = nullptr;
    }
    out->len = 0;
    out->proof_byte_len = 0;
}

} // extern "C"
