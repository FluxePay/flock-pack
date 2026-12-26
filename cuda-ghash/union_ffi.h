// Frozen C ABI for the Blackwell (sm_120) GPU Union Circuit Prover
// (`flock-bn254` / `prove_fast_ligerito_union_circuit_streaming` ->
// `R1csProofCircuitMerged` + `Commitment`).
//
// Design invariants:
//   * No global single-circuit `std::once_flag` caching: all circuit-static
//     CSRs, wiring descriptors, twiddles, and device scratch live inside an
//     explicit opaque `FlockUnionGpuContext*` handle.
//   * Every struct uses fixed-width types and explicit padding so C++ and Rust
//     `#[repr(C)]` layouts agree byte-for-byte.
//   * Output bytes match `bincode::serialize(&(proof, commitment))` (bincode v1
//     fixint + little-endian), with `proof_byte_len` marking the exact prefix
//     for standalone `R1csProofCircuitMerged`.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLOCK_UNION_ABI_VERSION 1u
#define FLOCK_MAX_LADDERS 16u
#define FLOCK_MAX_STRATA 64u
#define FLOCK_ERR_MSG_LEN 256u

// ---- Status / Error Codes --------------------------------------------------

typedef enum FlockUnionStatus {
    FLOCK_CUDA_OK = 0,
    FLOCK_CUDA_ERR_INVALID_ARG = 1,
    FLOCK_CUDA_ERR_NULL_PTR = 2,
    FLOCK_CUDA_ERR_UNSUPPORTED_CONFIG = 3,
    FLOCK_CUDA_ERR_BUFFER_TOO_SMALL = 4,
    FLOCK_CUDA_ERR_CALLBACK_FAILED = 5,
    FLOCK_CUDA_ERR_ABI_MISMATCH = 6,
    FLOCK_CUDA_ERR_CUDA = 100,
    FLOCK_CUDA_ERR_OOM = 101,
    FLOCK_CUDA_ERR_INTERNAL = 200,
} FlockUnionStatus;

typedef enum FlockPcsProfileKind {
    FLOCK_PROFILE_FAST = 0,
    FLOCK_PROFILE_FAST_AFFINE = 1,
    FLOCK_PROFILE_FAST_100 = 2,
    FLOCK_PROFILE_SLIM = 3,
    FLOCK_PROFILE_SLIM_AFFINE = 4,
    FLOCK_PROFILE_SLIM_100 = 5,
    FLOCK_PROFILE_SECURE = 6,
} FlockPcsProfileKind;

typedef enum FlockHashKind {
    FLOCK_HASH_BLAKE3 = 0,
    FLOCK_HASH_SHA256 = 1,
} FlockHashKind;

typedef enum FlockCellSlotKind {
    FLOCK_CELL_GATE = 0,
    FLOCK_CELL_PUBLIC = 1,
    FLOCK_CELL_PAD = 2,
} FlockCellSlotKind;

// ---- Core Field & Layout Primitives ----------------------------------------

typedef struct FlockF128 {
    uint64_t lo;
    uint64_t hi;
} FlockF128;

// Per-table SparseBinaryMatrix (A_0, B_0) CSR descriptors and Union slot
// geometry (`BooleanDenseSlot` + `Slot`).
// Optional CSC pointers may be NULL (device/context builds CSC if needed).
typedef struct FlockTableDesc {
    uint32_t k_log;
    uint32_t useful_bits;
    uint64_t slot_offset_bits;
    uint64_t n_t;
    uint64_t dense_word_start;
    uint32_t used_cols;
    int32_t  const_pin_col;       // -1 if None
    uint64_t slot_prefix;
    uint32_t slot_prefix_bits;
    uint32_t _pad0;

    uint32_t a_num_rows;
    uint32_t a_num_cols;
    uint64_t a_nnz;
    const uint32_t* a_row_ptr;    // len a_num_rows + 1
    const uint32_t* a_col_idx;    // len a_nnz
    const uint32_t* a_csc_col_ptr;// optional, len a_num_cols + 1 (nullable)
    const uint32_t* a_csc_row_idx;// optional, len a_nnz (nullable)

    uint32_t b_num_rows;
    uint32_t b_num_cols;
    uint64_t b_nnz;
    const uint32_t* b_row_ptr;    // len b_num_rows + 1
    const uint32_t* b_col_idx;    // len b_nnz
    const uint32_t* b_csc_col_ptr;// optional, len b_num_cols + 1 (nullable)
    const uint32_t* b_csc_row_idx;// optional, len b_nnz (nullable)
} FlockTableDesc;

typedef struct FlockPaddingRun {
    uint32_t k_log;
    uint32_t _pad0;
    uint64_t useful_bits_per_block;
    uint64_t n_blocks;
} FlockPaddingRun;

typedef struct FlockLiveInterval {
    uint64_t start;
    uint64_t end;
} FlockLiveInterval;

// ---- Circuit Wiring Descriptors (product_gkr, mu = nu + c_bits) ------------

typedef struct FlockCellSlotDesc {
    uint8_t  kind;                // FlockCellSlotKind
    uint8_t  pruned;              // 0 or 1
    uint8_t  is_gathered;         // 0 or 1
    uint8_t  is_public_col;       // 0 or 1
    uint32_t ty_or_pub_idx;       // registry ty for Gate, s for Public
    uint32_t word_col;            // IoWord::word_col for Gate
    uint32_t gkr_slot;            // Circuit::gkr_slot(iota)
    uint64_t live_count;          // live rows for this slot
    uint64_t dense_q_base;        // starting word offset in dense_q (Gate)
    uint64_t padded_word_base;    // CellSpace::gate_word_addr(iota, 0) (Gate)
    uint64_t slot_prefix;         // Slot::prefix (Gate)
    uint32_t slot_prefix_bits;    // Slot::prefix_bits (Gate)
    uint32_t col_bits;            // ty.k_log - 7 (Gate)
} FlockCellSlotDesc;

typedef struct FlockWiringDesc {
    uint32_t mu;
    uint32_t c_bits;
    uint32_t num_cell_slots;      // 1 << c_bits
    uint32_t num_gate_slots;
    uint32_t num_public_slots;
    uint32_t _pad0;
    uint64_t num_public_words;

    const FlockCellSlotDesc* cell_slots;    // len num_cell_slots
    const uint64_t* gkr_live_counts;        // len num_cell_slots (indexed by gkr_slot)
    const uint32_t* gkr_owner_slots;        // len num_cell_slots (gkr_slot -> iota)

    const uint32_t* gathered_slots;         // len num_gathered_slots
    uint32_t num_gathered_slots;
    uint32_t num_public_col_slots;
    const uint32_t* public_col_slots;       // len num_public_col_slots

    // Permutation sigma (len 2^mu) and/or copy_classes CSR (circuit.wires()).
    // At least one representation must be non-null.
    const uint32_t* sigma;                  // len sigma_len (nullable)
    uint64_t sigma_len;                     // 0 or (1 << mu)
    const uint32_t* copy_class_ptr;         // len num_copy_classes + 1 (nullable)
    const uint32_t* copy_class_cells;       // len num_wired_cells (nullable)
    uint32_t num_copy_classes;
    uint32_t _pad1;
    uint64_t num_wired_cells;
} FlockWiringDesc;

// ---- PCS & All 6 PcsParams Grinding Schedules ------------------------------

typedef struct FlockLevelSchedule {
    uint32_t log_block_len;
    uint32_t num_summands;
    uint32_t summand_depths[FLOCK_MAX_STRATA];
} FlockLevelSchedule;

typedef struct FlockPcsConfig {
    uint32_t m;                             // dense_m (e.g. 36)
    uint32_t log_inv_rate;                  // e.g. 1
    uint32_t log_batch_size;                // e.g. 6
    uint32_t num_lanes;                     // 0 => 1 << log_batch_size; else e.g. 60
    uint32_t profile;                       // FlockPcsProfileKind
    uint32_t merkle_hash;                   // FlockHashKind

    uint32_t initial_log_msg_cols;          // e.g. 23
    uint32_t initial_log_num_interleaved;   // e.g. 6
    uint32_t initial_k;                     // e.g. 6
    uint32_t recursive_steps;               // e.g. 4
    uint32_t num_levels;                    // recursive_steps + 1 <= FLOCK_MAX_LADDERS
    uint32_t _pad0;

    uint32_t log_inv_rates[FLOCK_MAX_LADDERS];
    uint32_t recursive_log_msg_cols[FLOCK_MAX_LADDERS];
    uint32_t recursive_ks[FLOCK_MAX_LADDERS];
    uint32_t queries[FLOCK_MAX_LADDERS];
    uint32_t grinding_bits[FLOCK_MAX_LADDERS];
    uint32_t fold_grinding_bits[FLOCK_MAX_LADDERS];
    uint32_t claim_batch_grinding_bits[FLOCK_MAX_LADDERS];
    uint32_t consistency_batch_grinding_bits[FLOCK_MAX_LADDERS];
    uint32_t ood_samples[FLOCK_MAX_LADDERS];
    FlockLevelSchedule stratified[FLOCK_MAX_LADDERS];
} FlockPcsConfig;

typedef struct FlockGrindingConfig {
    uint8_t  zc_enabled;
    uint8_t  elem_enabled;
    uint8_t  _pad0[2];

    // 1. ZerocheckGrinding
    uint32_t zc_initial_bits;
    uint32_t zc_skip_bits;
    uint32_t zc_round_bits;

    // 2. LincheckGrinding
    uint32_t lc_alpha_bits;
    uint32_t lc_beta_bits;
    uint32_t lc_round_bits;
    uint32_t lc_skip_bits;

    // 3. Element Grinding
    uint32_t elem_initial_bits;
    uint32_t elem_round_bits;
    uint32_t elem_alpha_bits;

    // 4. OpeningGrinding (ring switch + merged sumcheck + multipoint)
    uint32_t open_ring_switch_bits;
    uint32_t open_claim_batch_bits;
    uint32_t open_merged_round_bits;
    uint32_t open_mp_gamma_bits;
    uint32_t open_mp_round_bits;
    uint32_t open_mp_anchor_round_bits;

    // 5. BatchedGrinding (product_gkr)
    uint32_t gkr_fingerprint_bits;
    uint32_t gkr_lambda_bits;
    uint32_t gkr_round_bits;
    uint32_t gkr_close_bits;

    // 6. FoldGrinding (matrix_fold)
    uint32_t fold_combination_bits;
    uint32_t fold_round_bits;
} FlockGrindingConfig;

// ---- Context Creation & Per-Proof Invocation -------------------------------

typedef struct FlockUnionCtxConfig {
    int32_t  device_id;                     // -1 for current device
    uint32_t abi_version;                   // must equal FLOCK_UNION_ABI_VERSION
    uint64_t max_scratch_bytes;             // 0 = auto

    uint32_t nu;
    uint32_t m_total;
    uint32_t m_bool;
    uint32_t dense_m;
    uint64_t dense_words;
    uint64_t committed_words;

    uint8_t  registry_digest[32];
    uint8_t  circuit_digest[32];
    const uint8_t* domain;
    uint32_t domain_len;
    uint32_t num_tables;
    const FlockTableDesc* tables;

    // Optional precomputed GF(2^8) zerocheck round-1 tables (nullable).
    const uint8_t* zc_mcol;                 // 64 * 64 = 4096 B
    const uint8_t* zc_f8mul;                // 256 * 256 = 65536 B

    const FlockPaddingRun* bool_padding_runs;
    uint32_t num_bool_padding_runs;
    uint32_t num_union_padding_runs;
    const FlockPaddingRun* union_padding_runs;

    const FlockLiveInterval* live_intervals;
    uint32_t num_live_intervals;
    uint32_t _pad0;

    FlockWiringDesc wiring;
    FlockPcsConfig pcs;
    FlockGrindingConfig grinding;
} FlockUnionCtxConfig;

// Callback invoked when streaming `q` in chunks into pinned staging memory.
// Must write `word_count` F128 words starting at `word_offset` into `dst_pinned`
// and return 0 on success (non-zero aborts proving with FLOCK_CUDA_ERR_CALLBACK_FAILED).
typedef int32_t (*FlockQChunkCallback)(
    void* user_data,
    uint64_t word_offset,
    uint64_t word_count,
    FlockF128* dst_pinned);

typedef struct FlockQInput {
    const FlockF128* q_host;                // host pointer (nullable if q_chunk_cb != NULL)
    uint64_t q_len;                         // number of F128 words in dense q
    FlockQChunkCallback q_chunk_cb;         // optional chunked upload callback
    void* q_cb_user_data;
} FlockQInput;

typedef struct FlockUnionProofOutput {
    uint8_t* data;                          // bincode(R1csProofCircuitMerged, Commitment)
    uint64_t len;                           // total byte length
    uint64_t proof_byte_len;                // prefix byte length of R1csProofCircuitMerged
    uint64_t commit_ns;
    uint64_t zerocheck_ns;
    uint64_t lincheck_ns;
    uint64_t wiring_ns;
    uint64_t merged_open_ns;
    uint64_t gpu_pack_ns;
    uint64_t total_ns;
    uint64_t peak_vram_bytes;
    int32_t  cuda_error;
    uint32_t _pad0;
    char     error_msg[FLOCK_ERR_MSG_LEN];
} FlockUnionProofOutput;

typedef struct FlockUnionGpuContext FlockUnionGpuContext;

uint32_t flock_cuda_union_abi_version(void);

int32_t flock_cuda_union_ctx_create(
    const FlockUnionCtxConfig* cfg,
    FlockUnionGpuContext** out_ctx,
    char* err_buf,
    uint32_t err_buf_len);

void flock_cuda_union_ctx_free(FlockUnionGpuContext* ctx);

typedef struct FlockPackGate {
    uint16_t gate_dst;
    uint16_t expr0_dst;
    uint16_t expr1_dst;
    uint8_t  tag;
    uint8_t  len0;
    uint8_t  len1;
    uint8_t  _pad;
} FlockPackGate;

typedef struct FlockPackProgramDesc {
    uint64_t dense_word_start;
    uint32_t n_t;
    uint32_t real_used_words;
    uint32_t gates_len;
    uint32_t sources_len;
    uint32_t num_regs;
    uint32_t input_u32s;
    const FlockPackGate* gates;
    const uint16_t* sources;
} FlockPackProgramDesc;

typedef enum FlockGpuPackMode {
    FLOCK_PACK_SKIP                 = 0,
    FLOCK_PACK_GPU                  = 1,
    FLOCK_PACK_HOST_WORDS           = 2,
    FLOCK_PACK_BLAKE3_GPU           = 3,
    FLOCK_PACK_KECCAK_GPU           = 4,
    FLOCK_PACK_FP64_MUL_GPU         = 5,
    FLOCK_PACK_FP64_MUL2_GPU        = 6,
    FLOCK_PACK_FP64_EXT2_MUL_GPU    = 7,
    FLOCK_PACK_FP64_SLOT_DOT_GPU    = 8,
    FLOCK_PACK_FP64_EXT2_SLOT_DOT_GPU = 9,
} FlockGpuPackMode;

// Compact BLAKE3 compression input for FLOCK_PACK_BLAKE3_GPU (112 bytes/row).
// Matches Option-F BLAKE3 witness inputs: (cv[8], m[16], counter, block_len, flags).
typedef struct FlockBlake3Input {
    uint32_t cv[8];
    uint32_t m[16];
    uint64_t counter;
    uint32_t block_len;
    uint32_t flags;
} FlockBlake3Input;

// Compact Keccak-f[1600] input for FLOCK_PACK_KECCAK_GPU (200 bytes/row).
typedef struct FlockKeccakInput {
    uint64_t state[25];
} FlockKeccakInput;

// Compact Fp64PseudoMersenneMul input for FLOCK_PACK_FP64_MUL_GPU (16 bytes/row).
// Quotient and canonical product advice are computed on GPU.
typedef struct FlockFp64MulInput {
    uint64_t a;
    uint64_t b;
} FlockFp64MulInput;

// Compact 2-lane Fp64Mul2 input for FLOCK_PACK_FP64_MUL2_GPU (32 bytes/row).
// Quotient and canonical product advice for both lanes are computed on GPU.
typedef struct FlockFp64Mul2Input {
    uint64_t a0;
    uint64_t b0;
    uint64_t a1;
    uint64_t b1;
} FlockFp64Mul2Input;

// Compact Fp64Ext2Mul input for FLOCK_PACK_FP64_EXT2_MUL_GPU (32 bytes/row).
// Extension field product (c0, c1) and quotients (q0, q1) are computed on GPU.
typedef struct FlockFp64Ext2MulInput {
    uint64_t a0;
    uint64_t a1;
    uint64_t b0;
    uint64_t b1;
} FlockFp64Ext2MulInput;

// Compact Fp64SlotDot row input (280 bytes/row).
typedef struct FlockFp64SlotDotRow {
    uint64_t w[30];
    uint64_t acc_in[4]; // [acc_in[0][0], acc_in[0][1], acc_in[1][0], acc_in[1][1]]
    uint32_t chunk;
    uint32_t _pad0;
} FlockFp64SlotDotRow;

// Precomputed Fp64SlotDot chunk weights & CRT residues (3472 bytes/chunk).
typedef struct FlockFp64SlotDotChunk {
    uint64_t  w1[30][2];
    uint64_t  w2[30][2];
    uint64_t  bias[4];
    FlockF128 wgt_crt[4][30]; // [r][k] for r in 0..4, k in 0..30
    FlockF128 bias_crt[4];
    FlockF128 wgt_mod29[30];
    FlockF128 bias_mod29;
} FlockFp64SlotDotChunk;

// Descriptor passed via `FlockGpuPackTableInput::data` for FLOCK_PACK_FP64_SLOT_DOT_GPU.
typedef struct FlockFp64SlotDotInput {
    const FlockFp64SlotDotRow*   rows;
    uint64_t                     num_rows;
    const FlockFp64SlotDotChunk* chunks;
    uint64_t                     num_chunks;
} FlockFp64SlotDotInput;

// Compact Fp64Ext2SlotDot row input (152 bytes/row).
// Output CRT accumulators and quotient advice are computed on GPU.
typedef struct FlockFp64Ext2SlotDotRow {
    FlockF128 acc_in_odd[8];
    FlockF128 acc_in_pow2;
    uint32_t  w_chunk_idx; // flat index into w_chunks
    uint32_t  x_chunk_idx; // index into x_chunks
} FlockFp64Ext2SlotDotRow;

// Deduplicated public matrix chunk for Fp64Ext2SlotDot (2376 bytes/chunk).
typedef struct FlockFp64Ext2SlotDotWChunk {
    FlockF128 w_crt_odd[4][32];
    FlockF128 w_mod16[4][4];
    FlockF128 bw_odd[4];
    uint64_t  bw_pow2;
} FlockFp64Ext2SlotDotWChunk;

// Deduplicated witness x chunk for Fp64Ext2SlotDot (1192 bytes/chunk).
typedef struct FlockFp64Ext2SlotDotXChunk {
    FlockF128 x_crt_odd[2][32];
    FlockF128 x_mod16[2][4];
    FlockF128 bx_odd[2];
    uint16_t  bx_pow2[2];
    uint32_t  _pad0;
} FlockFp64Ext2SlotDotXChunk;

// Descriptor passed via `FlockGpuPackTableInput::data` for FLOCK_PACK_FP64_EXT2_SLOT_DOT_GPU.
typedef struct FlockFp64Ext2SlotDotInput {
    const FlockFp64Ext2SlotDotRow*    rows;
    uint64_t                          num_rows;
    const FlockFp64Ext2SlotDotWChunk* w_chunks;
    uint64_t                          num_w_chunks;
    const FlockFp64Ext2SlotDotXChunk* x_chunks;
    uint64_t                          num_x_chunks;
} FlockFp64Ext2SlotDotInput;

typedef struct FlockGpuPackTableInput {
    uint32_t mode;
    uint32_t _pad0;
    uint64_t dense_word_start;
    // Meaning of `len` / `data` by mode:
    //   FLOCK_PACK_SKIP:                   unused (0 / NULL)
    //   FLOCK_PACK_GPU:                    `len` u32 input words (`n_t * input_u32s`), `data` = const uint32_t*
    //   FLOCK_PACK_HOST_WORDS:             `len` F128 words (`used_cols * n_t`), `data` = const FlockF128*
    //   FLOCK_PACK_BLAKE3_GPU:             `len` rows (`n_t`), `data` = const FlockBlake3Input*
    //   FLOCK_PACK_KECCAK_GPU:             `len` rows (`n_t`), `data` = const FlockKeccakInput*
    //   FLOCK_PACK_FP64_MUL_GPU:           `len` rows (`n_t`), `data` = const FlockFp64MulInput*
    //   FLOCK_PACK_FP64_MUL2_GPU:          `len` rows (`n_t`), `data` = const FlockFp64Mul2Input*
    //   FLOCK_PACK_FP64_EXT2_MUL_GPU:      `len` rows (`n_t`), `data` = const FlockFp64Ext2MulInput*
    //   FLOCK_PACK_FP64_SLOT_DOT_GPU:      `len` rows (`n_t`), `data` = const FlockFp64SlotDotInput* (1 descriptor)
    //   FLOCK_PACK_FP64_EXT2_SLOT_DOT_GPU: `len` rows (`n_t`), `data` = const FlockFp64Ext2SlotDotInput* (1 descriptor)
    uint64_t len;
    const void* data;
    // Optional precomputed dense `(A_0 * z, B_0 * z)` for FLOCK_PACK_HOST_WORDS tables
    // (length `len` F128 words each, nullable). Eliminates sparse-matrix `eval_ab` in zerocheck.
    // Unused (NULL) for GPU-packed modes (computed directly on GPU).
    const void* a_data;
    const void* b_data;
} FlockGpuPackTableInput;

int32_t flock_cuda_union_ctx_register_pack_programs(
    FlockUnionGpuContext* ctx,
    uint32_t num_programs,
    const FlockPackProgramDesc* programs,
    char* err_buf,
    uint32_t err_buf_len);

int32_t flock_cuda_union_ctx_get_pack_staging(
    FlockUnionGpuContext* ctx,
    uint64_t min_u32s,
    uint32_t** out_ptr,
    char* err_buf,
    uint32_t err_buf_len);

int32_t flock_cuda_union_ctx_get_public_staging(
    FlockUnionGpuContext* ctx,
    uint64_t min_words,
    FlockF128** out_ptr,
    char* err_buf,
    uint32_t err_buf_len);

int32_t flock_cuda_prove_union_circuit(
    FlockUnionGpuContext* ctx,
    const FlockQInput* q_in,
    const FlockF128* public_words,
    uint64_t num_public_words,
    FlockUnionProofOutput* out);

int32_t flock_cuda_prove_union_circuit_gpu_pack(
    FlockUnionGpuContext* ctx,
    const FlockGpuPackTableInput* table_inputs,
    uint32_t num_tables,
    uint64_t q_len,
    const FlockF128* public_words,
    uint64_t num_public_words,
    FlockUnionProofOutput* out);

void flock_cuda_free_union_proof(FlockUnionProofOutput* out);

#ifdef __cplusplus
}
// Compile-time ABI layout guards (paired with const assertions in union_ffi.rs).
static_assert(sizeof(FlockPackGate) == 10, "FlockPackGate size mismatch");
static_assert(sizeof(FlockBlake3Input) == 112, "FlockBlake3Input size mismatch");
static_assert(alignof(FlockBlake3Input) == 8, "FlockBlake3Input align mismatch");
static_assert(offsetof(FlockBlake3Input, cv) == 0, "FlockBlake3Input::cv offset");
static_assert(offsetof(FlockBlake3Input, m) == 32, "FlockBlake3Input::m offset");
static_assert(offsetof(FlockBlake3Input, counter) == 96, "FlockBlake3Input::counter offset");
static_assert(offsetof(FlockBlake3Input, block_len) == 104, "FlockBlake3Input::block_len offset");
static_assert(offsetof(FlockBlake3Input, flags) == 108, "FlockBlake3Input::flags offset");
static_assert(sizeof(FlockKeccakInput) == 200, "FlockKeccakInput size mismatch");
static_assert(alignof(FlockKeccakInput) == 8, "FlockKeccakInput align mismatch");
static_assert(offsetof(FlockKeccakInput, state) == 0, "FlockKeccakInput::state offset");
static_assert(sizeof(FlockFp64MulInput) == 16, "FlockFp64MulInput size mismatch");
static_assert(alignof(FlockFp64MulInput) == 8, "FlockFp64MulInput align mismatch");
static_assert(offsetof(FlockFp64MulInput, b) == 8, "FlockFp64MulInput::b offset");
static_assert(sizeof(FlockFp64Mul2Input) == 32, "FlockFp64Mul2Input size mismatch");
static_assert(alignof(FlockFp64Mul2Input) == 8, "FlockFp64Mul2Input align mismatch");
static_assert(offsetof(FlockFp64Mul2Input, a1) == 16, "FlockFp64Mul2Input::a1 offset");
static_assert(sizeof(FlockFp64Ext2MulInput) == 32, "FlockFp64Ext2MulInput size mismatch");
static_assert(alignof(FlockFp64Ext2MulInput) == 8, "FlockFp64Ext2MulInput align mismatch");
static_assert(offsetof(FlockFp64Ext2MulInput, b0) == 16, "FlockFp64Ext2MulInput::b0 offset");
static_assert(sizeof(FlockFp64SlotDotRow) == 280, "FlockFp64SlotDotRow size mismatch");
static_assert(alignof(FlockFp64SlotDotRow) == 8, "FlockFp64SlotDotRow align mismatch");
static_assert(offsetof(FlockFp64SlotDotRow, acc_in) == 240, "FlockFp64SlotDotRow::acc_in offset");
static_assert(offsetof(FlockFp64SlotDotRow, chunk) == 272, "FlockFp64SlotDotRow::chunk offset");
static_assert(sizeof(FlockFp64SlotDotChunk) == 3472, "FlockFp64SlotDotChunk size mismatch");
static_assert(alignof(FlockFp64SlotDotChunk) == 8, "FlockFp64SlotDotChunk align mismatch");
static_assert(offsetof(FlockFp64SlotDotChunk, wgt_crt) == 992, "FlockFp64SlotDotChunk::wgt_crt offset");
static_assert(offsetof(FlockFp64SlotDotChunk, wgt_mod29) == 2976, "FlockFp64SlotDotChunk::wgt_mod29 offset");
static_assert(offsetof(FlockFp64SlotDotChunk, bias_mod29) == 3456, "FlockFp64SlotDotChunk::bias_mod29 offset");
static_assert(sizeof(void*) != 8 || sizeof(FlockFp64SlotDotInput) == 32, "FlockFp64SlotDotInput size mismatch");
static_assert(sizeof(FlockFp64Ext2SlotDotRow) == 152, "FlockFp64Ext2SlotDotRow size mismatch");
static_assert(alignof(FlockFp64Ext2SlotDotRow) == 8, "FlockFp64Ext2SlotDotRow align mismatch");
static_assert(offsetof(FlockFp64Ext2SlotDotRow, acc_in_pow2) == 128, "FlockFp64Ext2SlotDotRow::acc_in_pow2 offset");
static_assert(offsetof(FlockFp64Ext2SlotDotRow, w_chunk_idx) == 144, "FlockFp64Ext2SlotDotRow::w_chunk_idx offset");
static_assert(offsetof(FlockFp64Ext2SlotDotRow, x_chunk_idx) == 148, "FlockFp64Ext2SlotDotRow::x_chunk_idx offset");
static_assert(sizeof(FlockFp64Ext2SlotDotWChunk) == 2376, "FlockFp64Ext2SlotDotWChunk size mismatch");
static_assert(alignof(FlockFp64Ext2SlotDotWChunk) == 8, "FlockFp64Ext2SlotDotWChunk align mismatch");
static_assert(offsetof(FlockFp64Ext2SlotDotWChunk, w_mod16) == 2048, "FlockFp64Ext2SlotDotWChunk::w_mod16 offset");
static_assert(offsetof(FlockFp64Ext2SlotDotWChunk, bw_odd) == 2304, "FlockFp64Ext2SlotDotWChunk::bw_odd offset");
static_assert(offsetof(FlockFp64Ext2SlotDotWChunk, bw_pow2) == 2368, "FlockFp64Ext2SlotDotWChunk::bw_pow2 offset");
static_assert(sizeof(FlockFp64Ext2SlotDotXChunk) == 1192, "FlockFp64Ext2SlotDotXChunk size mismatch");
static_assert(alignof(FlockFp64Ext2SlotDotXChunk) == 8, "FlockFp64Ext2SlotDotXChunk align mismatch");
static_assert(offsetof(FlockFp64Ext2SlotDotXChunk, x_mod16) == 1024, "FlockFp64Ext2SlotDotXChunk::x_mod16 offset");
static_assert(offsetof(FlockFp64Ext2SlotDotXChunk, bx_odd) == 1152, "FlockFp64Ext2SlotDotXChunk::bx_odd offset");
static_assert(offsetof(FlockFp64Ext2SlotDotXChunk, bx_pow2) == 1184, "FlockFp64Ext2SlotDotXChunk::bx_pow2 offset");
static_assert(sizeof(void*) != 8 || sizeof(FlockFp64Ext2SlotDotInput) == 48, "FlockFp64Ext2SlotDotInput size mismatch");
static_assert(sizeof(void*) != 8 || sizeof(FlockPackProgramDesc) == 48, "FlockPackProgramDesc size mismatch");
static_assert(sizeof(void*) != 8 || sizeof(FlockGpuPackTableInput) == 48, "FlockGpuPackTableInput size mismatch");
static_assert(sizeof(FlockF128) == 16, "FlockF128 size mismatch");
static_assert(sizeof(FlockPaddingRun) == 24, "FlockPaddingRun size mismatch");
static_assert(sizeof(FlockLiveInterval) == 16, "FlockLiveInterval size mismatch");
static_assert(sizeof(FlockCellSlotDesc) == 56, "FlockCellSlotDesc size mismatch");
static_assert(sizeof(FlockLevelSchedule) == 4 * (2 + FLOCK_MAX_STRATA), "FlockLevelSchedule size mismatch");
static_assert(sizeof(FlockGrindingConfig) == 92, "FlockGrindingConfig size mismatch");
static_assert(sizeof(FlockPcsConfig) == 4848, "FlockPcsConfig size mismatch");
static_assert(sizeof(void*) != 8 || sizeof(FlockTableDesc) == 152, "FlockTableDesc size mismatch");
static_assert(sizeof(void*) != 8 || sizeof(FlockWiringDesc) == 128, "FlockWiringDesc size mismatch");
static_assert(sizeof(void*) != 8 || sizeof(FlockQInput) == 32, "FlockQInput size mismatch");
static_assert(sizeof(void*) != 8 || sizeof(FlockUnionProofOutput) == 352, "FlockUnionProofOutput size mismatch");
static_assert(sizeof(void*) != 8 || sizeof(FlockUnionCtxConfig) == 5264, "FlockUnionCtxConfig size mismatch");

static_assert(sizeof(void*) != 8 || offsetof(FlockTableDesc, a_num_rows) == 56, "FlockTableDesc::a_num_rows offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockTableDesc, a_row_ptr) == 72, "FlockTableDesc::a_row_ptr offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockTableDesc, b_num_rows) == 104, "FlockTableDesc::b_num_rows offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockTableDesc, b_row_ptr) == 120, "FlockTableDesc::b_row_ptr offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockWiringDesc, cell_slots) == 32, "FlockWiringDesc::cell_slots offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockWiringDesc, gathered_slots) == 56, "FlockWiringDesc::gathered_slots offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockWiringDesc, sigma) == 80, "FlockWiringDesc::sigma offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockWiringDesc, copy_class_ptr) == 96, "FlockWiringDesc::copy_class_ptr offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockWiringDesc, num_wired_cells) == 120, "FlockWiringDesc::num_wired_cells offset");
static_assert(offsetof(FlockPcsConfig, log_inv_rates) == 48, "FlockPcsConfig::log_inv_rates offset");
static_assert(offsetof(FlockPcsConfig, stratified) == 624, "FlockPcsConfig::stratified offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockUnionCtxConfig, registry_digest) == 48, "FlockUnionCtxConfig::registry_digest offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockUnionCtxConfig, tables) == 128, "FlockUnionCtxConfig::tables offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockUnionCtxConfig, wiring) == 192, "FlockUnionCtxConfig::wiring offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockUnionCtxConfig, pcs) == 320, "FlockUnionCtxConfig::pcs offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockUnionCtxConfig, grinding) == 5168, "FlockUnionCtxConfig::grinding offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockUnionProofOutput, proof_byte_len) == 16, "FlockUnionProofOutput::proof_byte_len offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockUnionProofOutput, gpu_pack_ns) == 64, "FlockUnionProofOutput::gpu_pack_ns offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockUnionProofOutput, total_ns) == 72, "FlockUnionProofOutput::total_ns offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockUnionProofOutput, cuda_error) == 88, "FlockUnionProofOutput::cuda_error offset");
static_assert(sizeof(void*) != 8 || offsetof(FlockUnionProofOutput, error_msg) == 96, "FlockUnionProofOutput::error_msg offset");
#endif
