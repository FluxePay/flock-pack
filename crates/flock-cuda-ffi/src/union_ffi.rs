//! Frozen C ABI bindings and RAII wrappers for the Blackwell (`sm_120`) GPU
//! union circuit prover (`cuda-ghash/union_ffi.h`).
//!
//! Gated on `#[cfg(feature = "gpu")]` so non-GPU builds are completely unaffected.

use std::{
    ffi::{CStr, c_char, c_void},
    fmt::{Display, Formatter, Result as FmtResult},
    ptr::NonNull,
    slice::from_raw_parts,
};

pub const FLOCK_UNION_ABI_VERSION: u32 = 1;
pub const FLOCK_MAX_LADDERS: usize = 16;
pub const FLOCK_MAX_STRATA: usize = 64;
pub const FLOCK_ERR_MSG_LEN: usize = 256;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlockUnionStatus {
    Ok = 0,
    InvalidArg = 1,
    NullPtr = 2,
    UnsupportedConfig = 3,
    BufferTooSmall = 4,
    CallbackFailed = 5,
    AbiMismatch = 6,
    Cuda = 100,
    Oom = 101,
    Internal = 200,
}

impl FlockUnionStatus {
    pub fn from_raw(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Ok),
            1 => Some(Self::InvalidArg),
            2 => Some(Self::NullPtr),
            3 => Some(Self::UnsupportedConfig),
            4 => Some(Self::BufferTooSmall),
            5 => Some(Self::CallbackFailed),
            6 => Some(Self::AbiMismatch),
            100 => Some(Self::Cuda),
            101 => Some(Self::Oom),
            200 => Some(Self::Internal),
            _ => None,
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlockPcsProfileKind {
    Fast = 0,
    FastAffine = 1,
    Fast100 = 2,
    Slim = 3,
    SlimAffine = 4,
    Slim100 = 5,
    Secure = 6,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlockHashKind {
    Blake3 = 0,
    Sha256 = 1,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlockCellSlotKind {
    Gate = 0,
    Public = 1,
    Pad = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockF128 {
    pub lo: u64,
    pub hi: u64,
}

impl FlockF128 {
    #[inline(always)]
    pub const fn from_u128(v: u128) -> Self {
        Self {
            lo: v as u64,
            hi: (v >> 64) as u64,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlockTableDesc {
    pub k_log: u32,
    pub useful_bits: u32,
    pub slot_offset_bits: u64,
    pub n_t: u64,
    pub dense_word_start: u64,
    pub used_cols: u32,
    pub const_pin_col: i32,
    pub slot_prefix: u64,
    pub slot_prefix_bits: u32,
    pub _pad0: u32,

    pub a_num_rows: u32,
    pub a_num_cols: u32,
    pub a_nnz: u64,
    pub a_row_ptr: *const u32,
    pub a_col_idx: *const u32,
    pub a_csc_col_ptr: *const u32,
    pub a_csc_row_idx: *const u32,

    pub b_num_rows: u32,
    pub b_num_cols: u32,
    pub b_nnz: u64,
    pub b_row_ptr: *const u32,
    pub b_col_idx: *const u32,
    pub b_csc_col_ptr: *const u32,
    pub b_csc_row_idx: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockPaddingRun {
    pub k_log: u32,
    pub _pad0: u32,
    pub useful_bits_per_block: u64,
    pub n_blocks: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockLiveInterval {
    pub start: u64,
    pub end: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockCellSlotDesc {
    pub kind: u8,
    pub pruned: u8,
    pub is_gathered: u8,
    pub is_public_col: u8,
    pub ty_or_pub_idx: u32,
    pub word_col: u32,
    pub gkr_slot: u32,
    pub live_count: u64,
    pub dense_q_base: u64,
    pub padded_word_base: u64,
    pub slot_prefix: u64,
    pub slot_prefix_bits: u32,
    pub col_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlockWiringDesc {
    pub mu: u32,
    pub c_bits: u32,
    pub num_cell_slots: u32,
    pub num_gate_slots: u32,
    pub num_public_slots: u32,
    pub _pad0: u32,
    pub num_public_words: u64,

    pub cell_slots: *const FlockCellSlotDesc,
    pub gkr_live_counts: *const u64,
    pub gkr_owner_slots: *const u32,

    pub gathered_slots: *const u32,
    pub num_gathered_slots: u32,
    pub num_public_col_slots: u32,
    pub public_col_slots: *const u32,

    pub sigma: *const u32,
    pub sigma_len: u64,
    pub copy_class_ptr: *const u32,
    pub copy_class_cells: *const u32,
    pub num_copy_classes: u32,
    pub _pad1: u32,
    pub num_wired_cells: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlockLevelSchedule {
    pub log_block_len: u32,
    pub num_summands: u32,
    pub summand_depths: [u32; FLOCK_MAX_STRATA],
}

impl Default for FlockLevelSchedule {
    fn default() -> Self {
        Self {
            log_block_len: 0,
            num_summands: 0,
            summand_depths: [0; FLOCK_MAX_STRATA],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlockPcsConfig {
    pub m: u32,
    pub log_inv_rate: u32,
    pub log_batch_size: u32,
    pub num_lanes: u32,
    pub profile: u32,
    pub merkle_hash: u32,

    pub initial_log_msg_cols: u32,
    pub initial_log_num_interleaved: u32,
    pub initial_k: u32,
    pub recursive_steps: u32,
    pub num_levels: u32,
    pub _pad0: u32,

    pub log_inv_rates: [u32; FLOCK_MAX_LADDERS],
    pub recursive_log_msg_cols: [u32; FLOCK_MAX_LADDERS],
    pub recursive_ks: [u32; FLOCK_MAX_LADDERS],
    pub queries: [u32; FLOCK_MAX_LADDERS],
    pub grinding_bits: [u32; FLOCK_MAX_LADDERS],
    pub fold_grinding_bits: [u32; FLOCK_MAX_LADDERS],
    pub claim_batch_grinding_bits: [u32; FLOCK_MAX_LADDERS],
    pub consistency_batch_grinding_bits: [u32; FLOCK_MAX_LADDERS],
    pub ood_samples: [u32; FLOCK_MAX_LADDERS],
    pub stratified: [FlockLevelSchedule; FLOCK_MAX_LADDERS],
}

impl Default for FlockPcsConfig {
    fn default() -> Self {
        Self {
            m: 0,
            log_inv_rate: 0,
            log_batch_size: 0,
            num_lanes: 0,
            profile: FlockPcsProfileKind::FastAffine as u32,
            merkle_hash: FlockHashKind::Blake3 as u32,
            initial_log_msg_cols: 0,
            initial_log_num_interleaved: 0,
            initial_k: 0,
            recursive_steps: 0,
            num_levels: 0,
            _pad0: 0,
            log_inv_rates: [0; FLOCK_MAX_LADDERS],
            recursive_log_msg_cols: [0; FLOCK_MAX_LADDERS],
            recursive_ks: [0; FLOCK_MAX_LADDERS],
            queries: [0; FLOCK_MAX_LADDERS],
            grinding_bits: [0; FLOCK_MAX_LADDERS],
            fold_grinding_bits: [0; FLOCK_MAX_LADDERS],
            claim_batch_grinding_bits: [0; FLOCK_MAX_LADDERS],
            consistency_batch_grinding_bits: [0; FLOCK_MAX_LADDERS],
            ood_samples: [0; FLOCK_MAX_LADDERS],
            stratified: [FlockLevelSchedule::default(); FLOCK_MAX_LADDERS],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockGrindingConfig {
    pub zc_enabled: u8,
    pub elem_enabled: u8,
    pub _pad0: [u8; 2],

    pub zc_initial_bits: u32,
    pub zc_skip_bits: u32,
    pub zc_round_bits: u32,

    pub lc_alpha_bits: u32,
    pub lc_beta_bits: u32,
    pub lc_round_bits: u32,
    pub lc_skip_bits: u32,

    pub elem_initial_bits: u32,
    pub elem_round_bits: u32,
    pub elem_alpha_bits: u32,

    pub open_ring_switch_bits: u32,
    pub open_claim_batch_bits: u32,
    pub open_merged_round_bits: u32,
    pub open_mp_gamma_bits: u32,
    pub open_mp_round_bits: u32,
    pub open_mp_anchor_round_bits: u32,

    pub gkr_fingerprint_bits: u32,
    pub gkr_lambda_bits: u32,
    pub gkr_round_bits: u32,
    pub gkr_close_bits: u32,

    pub fold_combination_bits: u32,
    pub fold_round_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlockUnionCtxConfig {
    pub device_id: i32,
    pub abi_version: u32,
    pub max_scratch_bytes: u64,

    pub nu: u32,
    pub m_total: u32,
    pub m_bool: u32,
    pub dense_m: u32,
    pub dense_words: u64,
    pub committed_words: u64,

    pub registry_digest: [u8; 32],
    pub circuit_digest: [u8; 32],
    pub domain: *const u8,
    pub domain_len: u32,
    pub num_tables: u32,
    pub tables: *const FlockTableDesc,

    pub zc_mcol: *const u8,
    pub zc_f8mul: *const u8,

    pub bool_padding_runs: *const FlockPaddingRun,
    pub num_bool_padding_runs: u32,
    pub num_union_padding_runs: u32,
    pub union_padding_runs: *const FlockPaddingRun,

    pub live_intervals: *const FlockLiveInterval,
    pub num_live_intervals: u32,
    pub _pad0: u32,

    pub wiring: FlockWiringDesc,
    pub pcs: FlockPcsConfig,
    pub grinding: FlockGrindingConfig,
}

pub type FlockQChunkCallback = Option<
    unsafe extern "C" fn(
        user_data: *mut c_void,
        word_offset: u64,
        word_count: u64,
        dst_pinned: *mut FlockF128,
    ) -> i32,
>;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlockQInput {
    pub q_host: *const FlockF128,
    pub q_len: u64,
    pub q_chunk_cb: FlockQChunkCallback,
    pub q_cb_user_data: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlockUnionProofOutput {
    pub data: *mut u8,
    pub len: u64,
    pub proof_byte_len: u64,
    pub commit_ns: u64,
    pub zerocheck_ns: u64,
    pub lincheck_ns: u64,
    pub wiring_ns: u64,
    pub merged_open_ns: u64,
    pub gpu_pack_ns: u64,
    pub total_ns: u64,
    pub peak_vram_bytes: u64,
    pub cuda_error: i32,
    pub _pad0: u32,
    pub error_msg: [c_char; FLOCK_ERR_MSG_LEN],
}

impl Default for FlockUnionProofOutput {
    fn default() -> Self {
        Self {
            data: std::ptr::null_mut(),
            len: 0,
            proof_byte_len: 0,
            commit_ns: 0,
            zerocheck_ns: 0,
            lincheck_ns: 0,
            wiring_ns: 0,
            merged_open_ns: 0,
            gpu_pack_ns: 0,
            total_ns: 0,
            peak_vram_bytes: 0,
            cuda_error: 0,
            _pad0: 0,
            error_msg: [0; FLOCK_ERR_MSG_LEN],
        }
    }
}

#[repr(C)]
pub struct FlockUnionGpuContext {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlockPackGate {
    pub gate_dst: u16,
    pub expr0_dst: u16,
    pub expr1_dst: u16,
    pub tag: u8,
    pub len0: u8,
    pub len1: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlockPackProgramDesc {
    pub dense_word_start: u64,
    pub n_t: u32,
    pub real_used_words: u32,
    pub gates_len: u32,
    pub sources_len: u32,
    pub num_regs: u32,
    pub input_u32s: u32,
    pub gates: *const FlockPackGate,
    pub sources: *const u16,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlockGpuPackMode {
    Skip = 0,
    Gpu = 1,
    HostWords = 2,
    Blake3Gpu = 3,
    KeccakGpu = 4,
    Fp64MulGpu = 5,
    Fp64Mul2Gpu = 6,
    Fp64Ext2MulGpu = 7,
    Fp64SlotDotGpu = 8,
    Fp64Ext2SlotDotGpu = 9,
}

/// Compact BLAKE3 compression input for [`FlockGpuPackMode::Blake3Gpu`]
/// (112 bytes/row).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockBlake3Input {
    pub cv: [u32; 8],
    pub m: [u32; 16],
    pub counter: u64,
    pub block_len: u32,
    pub flags: u32,
}

/// Compact Keccak-f[1600] permutation input for [`FlockGpuPackMode::KeccakGpu`]
/// (200 bytes/row).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockKeccakInput {
    pub state: [u64; 25],
}

/// Compact `Fp64PseudoMersenneMul` input for [`FlockGpuPackMode::Fp64MulGpu`]
/// (16 bytes/row; quotient and product advice computed on GPU).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockFp64MulInput {
    pub a: u64,
    pub b: u64,
}

/// Compact 2-lane `Fp64Mul2` input for [`FlockGpuPackMode::Fp64Mul2Gpu`]
/// (32 bytes/row; advice for both lanes computed on GPU).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockFp64Mul2Input {
    pub a0: u64,
    pub b0: u64,
    pub a1: u64,
    pub b1: u64,
}

/// Compact `Fp64Ext2Mul` input for [`FlockGpuPackMode::Fp64Ext2MulGpu`]
/// (32 bytes/row; product and quotient advice computed on GPU).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockFp64Ext2MulInput {
    pub a0: u64,
    pub a1: u64,
    pub b0: u64,
    pub b1: u64,
}

/// Compact `Fp64SlotDot` row input (280 bytes/row).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockFp64SlotDotRow {
    pub w: [u64; 30],
    pub acc_in: [u64; 4],
    pub chunk: u32,
    pub _pad0: u32,
}

/// Precomputed `Fp64SlotDot` chunk weights and CRT residues (3472 bytes/chunk).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlockFp64SlotDotChunk {
    pub w1: [[u64; 2]; 30],
    pub w2: [[u64; 2]; 30],
    pub bias: [u64; 4],
    pub wgt_crt: [[FlockF128; 30]; 4],
    pub bias_crt: [FlockF128; 4],
    pub wgt_mod29: [FlockF128; 30],
    pub bias_mod29: FlockF128,
}

/// Descriptor passed via `FlockGpuPackTableInput::data` for [`FlockGpuPackMode::Fp64SlotDotGpu`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlockFp64SlotDotInput {
    pub rows: *const FlockFp64SlotDotRow,
    pub num_rows: u64,
    pub chunks: *const FlockFp64SlotDotChunk,
    pub num_chunks: u64,
}

/// Compact `Fp64Ext2SlotDot` row input (152 bytes/row; advice computed on GPU).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlockFp64Ext2SlotDotRow {
    pub acc_in_odd: [FlockF128; 8],
    pub acc_in_pow2: FlockF128,
    pub w_chunk_idx: u32,
    pub x_chunk_idx: u32,
}

/// Deduplicated public matrix chunk for `Fp64Ext2SlotDot` (2376 bytes/chunk).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlockFp64Ext2SlotDotWChunk {
    pub w_crt_odd: [[FlockF128; 32]; 4],
    pub w_mod16: [[FlockF128; 4]; 4],
    pub bw_odd: [FlockF128; 4],
    pub bw_pow2: u64,
}

/// Deduplicated witness x chunk for `Fp64Ext2SlotDot` (1192 bytes/chunk).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlockFp64Ext2SlotDotXChunk {
    pub x_crt_odd: [[FlockF128; 32]; 2],
    pub x_mod16: [[FlockF128; 4]; 2],
    pub bx_odd: [FlockF128; 2],
    pub bx_pow2: [u16; 2],
    pub _pad0: u32,
}

/// Descriptor passed via `FlockGpuPackTableInput::data` for [`FlockGpuPackMode::Fp64Ext2SlotDotGpu`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlockFp64Ext2SlotDotInput {
    pub rows: *const FlockFp64Ext2SlotDotRow,
    pub num_rows: u64,
    pub w_chunks: *const FlockFp64Ext2SlotDotWChunk,
    pub num_w_chunks: u64,
    pub x_chunks: *const FlockFp64Ext2SlotDotXChunk,
    pub num_x_chunks: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FlockGpuPackTableInput {
    pub mode: u32,
    pub _pad0: u32,
    pub dense_word_start: u64,
    pub len: u64,
    pub data: *const c_void,
    pub a_data: *const c_void,
    pub b_data: *const c_void,
}

unsafe extern "C" {
    pub fn flock_cuda_union_abi_version() -> u32;

    pub fn flock_cuda_union_ctx_create(
        cfg: *const FlockUnionCtxConfig,
        out_ctx: *mut *mut FlockUnionGpuContext,
        err_buf: *mut c_char,
        err_buf_len: u32,
    ) -> i32;

    pub fn flock_cuda_union_ctx_free(ctx: *mut FlockUnionGpuContext);

    pub fn flock_cuda_union_ctx_register_pack_programs(
        ctx: *mut FlockUnionGpuContext,
        num_programs: u32,
        programs: *const FlockPackProgramDesc,
        err_buf: *mut c_char,
        err_buf_len: u32,
    ) -> i32;

    pub fn flock_cuda_union_ctx_get_pack_staging(
        ctx: *mut FlockUnionGpuContext,
        min_u32s: u64,
        out_ptr: *mut *mut u32,
        err_buf: *mut c_char,
        err_buf_len: u32,
    ) -> i32;

    pub fn flock_cuda_union_ctx_get_public_staging(
        ctx: *mut FlockUnionGpuContext,
        min_words: u64,
        out_ptr: *mut *mut FlockF128,
        err_buf: *mut c_char,
        err_buf_len: u32,
    ) -> i32;

    pub fn flock_cuda_prove_union_circuit(
        ctx: *mut FlockUnionGpuContext,
        q_in: *const FlockQInput,
        public_words: *const FlockF128,
        num_public_words: u64,
        out: *mut FlockUnionProofOutput,
    ) -> i32;

    pub fn flock_cuda_prove_union_circuit_gpu_pack(
        ctx: *mut FlockUnionGpuContext,
        table_inputs: *const FlockGpuPackTableInput,
        num_tables: u32,
        q_len: u64,
        public_words: *const FlockF128,
        num_public_words: u64,
        out: *mut FlockUnionProofOutput,
    ) -> i32;

    pub fn flock_cuda_free_union_proof(out: *mut FlockUnionProofOutput);
}

// ---- Safe RAII Wrappers ----------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnionFfiError {
    pub code: i32,
    pub cuda_error: i32,
    pub message: String,
}

impl Display for UnionFfiError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(
            f,
            "flock-cuda-ffi error code={} cuda_error={}: {}",
            self.code, self.cuda_error, self.message
        )
    }
}

impl std::error::Error for UnionFfiError {}

fn cstr_buf_to_string(buf: &[c_char]) -> String {
    let nul_pos = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let bytes: Vec<u8> = buf[..nul_pos].iter().map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Owned GPU union prover context (replaces legacy `std::once_flag` global
/// single-circuit caching). Safe to share across sequential proves; callers
/// must not invoke `prove` concurrently on the same context without external
/// synchronization.
pub struct UnionGpuContext {
    ptr: NonNull<FlockUnionGpuContext>,
}

// SAFETY: Opaque CUDA context handle holds device pointers/streams/arena state
// safe to move across host threads.
unsafe impl Send for UnionGpuContext {}

impl UnionGpuContext {
    /// Create a new GPU union prover context from a frozen `FlockUnionCtxConfig`.
    ///
    /// # Safety
    /// All non-null pointers referenced inside `cfg` (CSRs, wiring descriptors,
    /// tables, padding runs, domain) must remain valid for the duration of this call.
    pub unsafe fn create(cfg: &FlockUnionCtxConfig) -> Result<Self, UnionFfiError> {
        let mut raw: *mut FlockUnionGpuContext = std::ptr::null_mut();
        let mut err_buf = [0 as c_char; FLOCK_ERR_MSG_LEN];
        let rc = unsafe {
            flock_cuda_union_ctx_create(
                cfg as *const FlockUnionCtxConfig,
                &mut raw as *mut *mut FlockUnionGpuContext,
                err_buf.as_mut_ptr(),
                FLOCK_ERR_MSG_LEN as u32,
            )
        };
        if rc != FlockUnionStatus::Ok as i32 {
            let msg = if err_buf[0] != 0 {
                unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("flock_cuda_union_ctx_create failed with status {rc}")
            };
            return Err(UnionFfiError {
                code: rc,
                cuda_error: 0,
                message: msg,
            });
        }
        let ptr = NonNull::new(raw).ok_or_else(|| UnionFfiError {
            code: FlockUnionStatus::Internal as i32,
            cuda_error: 0,
            message: "flock_cuda_union_ctx_create returned OK with null context".to_owned(),
        })?;
        Ok(Self { ptr })
    }

    pub fn as_ptr(&self) -> *mut FlockUnionGpuContext {
        self.ptr.as_ptr()
    }

    /// Prove a union circuit instance on the GPU.
    ///
    /// # Safety
    /// `q_in` and `public_words` must reference valid host memory or a valid
    /// chunk callback matching the context geometry.
    pub unsafe fn prove(
        &mut self,
        q_in: &FlockQInput,
        public_words: &[FlockF128],
    ) -> Result<UnionProofOutput, UnionFfiError> {
        let mut raw = FlockUnionProofOutput::default();
        let rc = unsafe {
            flock_cuda_prove_union_circuit(
                self.ptr.as_ptr(),
                q_in as *const FlockQInput,
                public_words.as_ptr(),
                public_words.len() as u64,
                &mut raw as *mut FlockUnionProofOutput,
            )
        };
        if rc != FlockUnionStatus::Ok as i32 {
            let msg = cstr_buf_to_string(&raw.error_msg);
            let cuda_error = raw.cuda_error;
            unsafe { flock_cuda_free_union_proof(&mut raw) };
            return Err(UnionFfiError {
                code: rc,
                cuda_error,
                message: if msg.is_empty() {
                    format!("flock_cuda_prove_union_circuit failed with status {rc}")
                } else {
                    msg
                },
            });
        }
        Ok(UnionProofOutput { raw })
    }

    /// Register compact GPU GatePrograms for direct-to-`d_q` witness packing.
    ///
    /// # Safety
    /// All gate and source pointers inside `programs` must remain valid for the duration of this call.
    pub unsafe fn register_pack_programs(
        &mut self,
        programs: &[FlockPackProgramDesc],
    ) -> Result<(), UnionFfiError> {
        let mut err_buf = [0 as c_char; FLOCK_ERR_MSG_LEN];
        let rc = unsafe {
            flock_cuda_union_ctx_register_pack_programs(
                self.ptr.as_ptr(),
                programs.len() as u32,
                programs.as_ptr(),
                err_buf.as_mut_ptr(),
                FLOCK_ERR_MSG_LEN as u32,
            )
        };
        if rc != FlockUnionStatus::Ok as i32 {
            let msg = if err_buf[0] != 0 {
                unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("flock_cuda_union_ctx_register_pack_programs failed with status {rc}")
            };
            return Err(UnionFfiError {
                code: rc,
                cuda_error: 0,
                message: msg,
            });
        }
        Ok(())
    }

    /// Obtain a reusable pinned host staging buffer of at least `min_u32s` `u32` words
    /// owned by this context so callers can stage `FLOCK_PACK_GPU` inputs directly into
    /// pinned DMA memory with zero intermediate `memcpy`.
    ///
    /// # Safety
    /// The returned pointer remains valid for writes/reads until the next call to
    /// `pack_staging_ptr` with a larger `min_u32s` or until `self` is dropped.
    pub unsafe fn pack_staging_ptr(&mut self, min_u32s: usize) -> Result<*mut u32, UnionFfiError> {
        let mut raw_ptr: *mut u32 = std::ptr::null_mut();
        let mut err_buf = [0 as c_char; FLOCK_ERR_MSG_LEN];
        let rc = unsafe {
            flock_cuda_union_ctx_get_pack_staging(
                self.ptr.as_ptr(),
                min_u32s as u64,
                &mut raw_ptr as *mut *mut u32,
                err_buf.as_mut_ptr(),
                FLOCK_ERR_MSG_LEN as u32,
            )
        };
        if rc != FlockUnionStatus::Ok as i32 {
            let msg = if err_buf[0] != 0 {
                unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("flock_cuda_union_ctx_get_pack_staging failed with status {rc}")
            };
            return Err(UnionFfiError {
                code: rc,
                cuda_error: 0,
                message: msg,
            });
        }
        if min_u32s > 0 && raw_ptr.is_null() {
            return Err(UnionFfiError {
                code: FlockUnionStatus::Internal as i32,
                cuda_error: 0,
                message: "flock_cuda_union_ctx_get_pack_staging returned OK with null ptr".to_owned(),
            });
        }
        Ok(raw_ptr)
    }

    /// Obtain a reusable pinned host staging buffer of at least `min_words` `FlockF128` public
    /// words owned by this context so callers avoid fresh pageable `Vec<FlockF128>` allocation
    /// and pageable H2D stalls on every batch.
    ///
    /// # Safety
    /// The returned pointer remains valid for writes/reads until the next call to
    /// `public_staging_ptr` with a larger `min_words` or until `self` is dropped.
    pub unsafe fn public_staging_ptr(
        &mut self,
        min_words: usize,
    ) -> Result<*mut FlockF128, UnionFfiError> {
        let mut raw_ptr: *mut FlockF128 = std::ptr::null_mut();
        let mut err_buf = [0 as c_char; FLOCK_ERR_MSG_LEN];
        let rc = unsafe {
            flock_cuda_union_ctx_get_public_staging(
                self.ptr.as_ptr(),
                min_words as u64,
                &mut raw_ptr as *mut *mut FlockF128,
                err_buf.as_mut_ptr(),
                FLOCK_ERR_MSG_LEN as u32,
            )
        };
        if rc != FlockUnionStatus::Ok as i32 {
            let msg = if err_buf[0] != 0 {
                unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("flock_cuda_union_ctx_get_public_staging failed with status {rc}")
            };
            return Err(UnionFfiError {
                code: rc,
                cuda_error: 0,
                message: msg,
            });
        }
        if min_words > 0 && raw_ptr.is_null() {
            return Err(UnionFfiError {
                code: FlockUnionStatus::Internal as i32,
                cuda_error: 0,
                message: "flock_cuda_union_ctx_get_public_staging returned OK with null ptr"
                    .to_owned(),
            });
        }
        Ok(raw_ptr)
    }

    /// Prove a union circuit using registered GPU GatePrograms to pack `d_q` directly on GPU.
    ///
    /// # Safety
    /// All `data` pointers in `table_inputs` and `public_words` must remain valid for this call.
    pub unsafe fn prove_gpu_pack(
        &mut self,
        table_inputs: &[FlockGpuPackTableInput],
        q_len: u64,
        public_words: &[FlockF128],
    ) -> Result<UnionProofOutput, UnionFfiError> {
        let mut raw = FlockUnionProofOutput::default();
        let rc = unsafe {
            flock_cuda_prove_union_circuit_gpu_pack(
                self.ptr.as_ptr(),
                table_inputs.as_ptr(),
                table_inputs.len() as u32,
                q_len,
                public_words.as_ptr(),
                public_words.len() as u64,
                &mut raw as *mut FlockUnionProofOutput,
            )
        };
        if rc != FlockUnionStatus::Ok as i32 {
            let msg = cstr_buf_to_string(&raw.error_msg);
            let cuda_error = raw.cuda_error;
            unsafe { flock_cuda_free_union_proof(&mut raw) };
            return Err(UnionFfiError {
                code: rc,
                cuda_error,
                message: if msg.is_empty() {
                    format!("flock_cuda_prove_union_circuit_gpu_pack failed with status {rc}")
                } else {
                    msg
                },
            });
        }
        Ok(UnionProofOutput { raw })
    }
}

impl Drop for UnionGpuContext {
    fn drop(&mut self) {
        unsafe { flock_cuda_union_ctx_free(self.ptr.as_ptr()) };
    }
}

/// Owned proof buffer + phase diagnostics returned by [`UnionGpuContext::prove`].
pub struct UnionProofOutput {
    raw: FlockUnionProofOutput,
}

impl UnionProofOutput {
    /// Full serialized `bincode::serialize(&(proof, commitment))` byte slice.
    pub fn as_bytes(&self) -> &[u8] {
        if self.raw.data.is_null() || self.raw.len == 0 {
            return &[];
        }
        unsafe { from_raw_parts(self.raw.data, self.raw.len as usize) }
    }

    /// Standalone `R1csProofCircuitMerged` serialized byte prefix.
    pub fn proof_bytes(&self) -> &[u8] {
        let full = self.as_bytes();
        let n = (self.raw.proof_byte_len as usize).min(full.len());
        &full[..n]
    }

    pub fn commit_ns(&self) -> u64 {
        self.raw.commit_ns
    }
    pub fn zerocheck_ns(&self) -> u64 {
        self.raw.zerocheck_ns
    }
    pub fn lincheck_ns(&self) -> u64 {
        self.raw.lincheck_ns
    }
    pub fn wiring_ns(&self) -> u64 {
        self.raw.wiring_ns
    }
    pub fn merged_open_ns(&self) -> u64 {
        self.raw.merged_open_ns
    }
    pub fn gpu_pack_ns(&self) -> u64 {
        self.raw.gpu_pack_ns
    }
    pub fn total_ns(&self) -> u64 {
        self.raw.total_ns
    }
    pub fn peak_vram_bytes(&self) -> u64 {
        self.raw.peak_vram_bytes
    }
}

impl Drop for UnionProofOutput {
    fn drop(&mut self) {
        unsafe { flock_cuda_free_union_proof(&mut self.raw) };
    }
}

// Compile-time ABI layout guards (paired with static_asserts in union_ffi.h).
const _: () = {
    use core::mem::{align_of, offset_of, size_of};

    assert!(size_of::<FlockF128>() == 16);
    assert!(align_of::<FlockF128>() == 8);
    assert!(size_of::<FlockPackGate>() == 10);
    assert!(size_of::<FlockBlake3Input>() == 112);
    assert!(align_of::<FlockBlake3Input>() == 8);
    assert!(offset_of!(FlockBlake3Input, cv) == 0);
    assert!(offset_of!(FlockBlake3Input, m) == 32);
    assert!(offset_of!(FlockBlake3Input, counter) == 96);
    assert!(offset_of!(FlockBlake3Input, block_len) == 104);
    assert!(offset_of!(FlockBlake3Input, flags) == 108);
    assert!(size_of::<FlockKeccakInput>() == 200);
    assert!(align_of::<FlockKeccakInput>() == 8);
    assert!(offset_of!(FlockKeccakInput, state) == 0);
    assert!(size_of::<FlockFp64MulInput>() == 16);
    assert!(align_of::<FlockFp64MulInput>() == 8);
    assert!(offset_of!(FlockFp64MulInput, b) == 8);
    assert!(size_of::<FlockFp64Mul2Input>() == 32);
    assert!(align_of::<FlockFp64Mul2Input>() == 8);
    assert!(offset_of!(FlockFp64Mul2Input, a1) == 16);
    assert!(size_of::<FlockFp64Ext2MulInput>() == 32);
    assert!(align_of::<FlockFp64Ext2MulInput>() == 8);
    assert!(offset_of!(FlockFp64Ext2MulInput, b0) == 16);
    assert!(size_of::<FlockFp64SlotDotRow>() == 280);
    assert!(align_of::<FlockFp64SlotDotRow>() == 8);
    assert!(offset_of!(FlockFp64SlotDotRow, acc_in) == 240);
    assert!(offset_of!(FlockFp64SlotDotRow, chunk) == 272);
    assert!(size_of::<FlockFp64SlotDotChunk>() == 3472);
    assert!(align_of::<FlockFp64SlotDotChunk>() == 8);
    assert!(offset_of!(FlockFp64SlotDotChunk, wgt_crt) == 992);
    assert!(offset_of!(FlockFp64SlotDotChunk, wgt_mod29) == 2976);
    assert!(offset_of!(FlockFp64SlotDotChunk, bias_mod29) == 3456);
    assert!(size_of::<FlockFp64Ext2SlotDotRow>() == 152);
    assert!(align_of::<FlockFp64Ext2SlotDotRow>() == 8);
    assert!(offset_of!(FlockFp64Ext2SlotDotRow, acc_in_pow2) == 128);
    assert!(offset_of!(FlockFp64Ext2SlotDotRow, w_chunk_idx) == 144);
    assert!(offset_of!(FlockFp64Ext2SlotDotRow, x_chunk_idx) == 148);
    assert!(size_of::<FlockFp64Ext2SlotDotWChunk>() == 2376);
    assert!(align_of::<FlockFp64Ext2SlotDotWChunk>() == 8);
    assert!(offset_of!(FlockFp64Ext2SlotDotWChunk, w_mod16) == 2048);
    assert!(offset_of!(FlockFp64Ext2SlotDotWChunk, bw_odd) == 2304);
    assert!(offset_of!(FlockFp64Ext2SlotDotWChunk, bw_pow2) == 2368);
    assert!(size_of::<FlockFp64Ext2SlotDotXChunk>() == 1192);
    assert!(align_of::<FlockFp64Ext2SlotDotXChunk>() == 8);
    assert!(offset_of!(FlockFp64Ext2SlotDotXChunk, x_mod16) == 1024);
    assert!(offset_of!(FlockFp64Ext2SlotDotXChunk, bx_odd) == 1152);
    assert!(offset_of!(FlockFp64Ext2SlotDotXChunk, bx_pow2) == 1184);
    assert!(size_of::<FlockPaddingRun>() == 24);
    assert!(size_of::<FlockLiveInterval>() == 16);
    assert!(size_of::<FlockCellSlotDesc>() == 56);
    assert!(size_of::<FlockLevelSchedule>() == 4 * (2 + FLOCK_MAX_STRATA));
    assert!(size_of::<FlockGrindingConfig>() == 92);
    assert!(size_of::<FlockPcsConfig>() == 4848);
    assert!(offset_of!(FlockPcsConfig, log_inv_rates) == 48);
    assert!(offset_of!(FlockPcsConfig, stratified) == 624);

    if size_of::<usize>() == 8 {
        assert!(size_of::<FlockPackProgramDesc>() == 48);
        assert!(size_of::<FlockGpuPackTableInput>() == 48);
        assert!(size_of::<FlockFp64SlotDotInput>() == 32);
        assert!(size_of::<FlockFp64Ext2SlotDotInput>() == 48);
        assert!(size_of::<FlockTableDesc>() == 152);
        assert!(size_of::<FlockWiringDesc>() == 128);
        assert!(size_of::<FlockQInput>() == 32);
        assert!(size_of::<FlockUnionProofOutput>() == 352);
        assert!(size_of::<FlockUnionCtxConfig>() == 5264);

        assert!(offset_of!(FlockTableDesc, a_num_rows) == 56);
        assert!(offset_of!(FlockTableDesc, a_row_ptr) == 72);
        assert!(offset_of!(FlockTableDesc, b_num_rows) == 104);
        assert!(offset_of!(FlockTableDesc, b_row_ptr) == 120);
        assert!(offset_of!(FlockWiringDesc, cell_slots) == 32);
        assert!(offset_of!(FlockWiringDesc, gathered_slots) == 56);
        assert!(offset_of!(FlockWiringDesc, sigma) == 80);
        assert!(offset_of!(FlockWiringDesc, copy_class_ptr) == 96);
        assert!(offset_of!(FlockWiringDesc, num_wired_cells) == 120);
        assert!(offset_of!(FlockUnionCtxConfig, registry_digest) == 48);
        assert!(offset_of!(FlockUnionCtxConfig, tables) == 128);
        assert!(offset_of!(FlockUnionCtxConfig, wiring) == 192);
        assert!(offset_of!(FlockUnionCtxConfig, pcs) == 320);
        assert!(offset_of!(FlockUnionCtxConfig, grinding) == 5168);
        assert!(offset_of!(FlockUnionProofOutput, proof_byte_len) == 16);
        assert!(offset_of!(FlockUnionProofOutput, gpu_pack_ns) == 64);
        assert!(offset_of!(FlockUnionProofOutput, total_ns) == 72);
        assert!(offset_of!(FlockUnionProofOutput, cuda_error) == 88);
        assert!(offset_of!(FlockUnionProofOutput, error_msg) == 96);
    }
};

#[cfg(test)]
mod tests {
    use core::mem::{align_of, offset_of, size_of};
    use std::ffi::c_char;

    use super::{
        FLOCK_ERR_MSG_LEN, FLOCK_MAX_LADDERS, FLOCK_MAX_STRATA, FLOCK_UNION_ABI_VERSION,
        FlockBlake3Input, FlockCellSlotDesc, FlockF128, FlockGpuPackMode, FlockGpuPackTableInput,
        FlockGrindingConfig, FlockKeccakInput, FlockLevelSchedule, FlockLiveInterval,
        FlockPaddingRun, FlockPcsConfig, FlockQInput, FlockTableDesc, FlockUnionCtxConfig,
        FlockUnionProofOutput, FlockWiringDesc, cstr_buf_to_string,
    };

    #[test]
    fn c_abi_struct_layouts_are_deterministic() {
        assert_eq!(size_of::<FlockF128>(), 16);
        assert_eq!(align_of::<FlockF128>(), 8);

        assert_eq!(size_of::<FlockPaddingRun>(), 24);
        assert_eq!(size_of::<FlockLiveInterval>(), 16);
        assert_eq!(size_of::<FlockCellSlotDesc>(), 56);
        assert_eq!(size_of::<FlockLevelSchedule>(), 4 * (2 + FLOCK_MAX_STRATA));
        assert_eq!(size_of::<FlockGrindingConfig>(), 92);

        // Pointer-bearing structs assume 64-bit targets (Linux x86_64/aarch64).
        if size_of::<usize>() == 8 {
            assert_eq!(size_of::<FlockTableDesc>(), 152);
            assert_eq!(size_of::<FlockWiringDesc>(), 128);
            assert_eq!(size_of::<FlockQInput>(), 32);
            assert_eq!(
                size_of::<FlockUnionProofOutput>(),
                11 * 8 + 8 + FLOCK_ERR_MSG_LEN
            );
            assert_eq!(
                size_of::<FlockPcsConfig>(),
                12 * 4
                    + 9 * 4 * FLOCK_MAX_LADDERS
                    + FLOCK_MAX_LADDERS * size_of::<FlockLevelSchedule>()
            );
            assert_eq!(size_of::<FlockUnionCtxConfig>(), 5264);
        }
    }

    #[test]
    fn blake3_gpu_pack_abi_layout_matches_c_header() {
        assert_eq!(FLOCK_UNION_ABI_VERSION, 1);
        assert_eq!(FlockGpuPackMode::Skip as u32, 0);
        assert_eq!(FlockGpuPackMode::Gpu as u32, 1);
        assert_eq!(FlockGpuPackMode::HostWords as u32, 2);
        assert_eq!(FlockGpuPackMode::Blake3Gpu as u32, 3);
        assert_eq!(FlockGpuPackMode::KeccakGpu as u32, 4);
        assert_eq!(FlockGpuPackMode::Fp64MulGpu as u32, 5);
        assert_eq!(FlockGpuPackMode::Fp64Mul2Gpu as u32, 6);
        assert_eq!(FlockGpuPackMode::Fp64Ext2MulGpu as u32, 7);
        assert_eq!(FlockGpuPackMode::Fp64SlotDotGpu as u32, 8);
        assert_eq!(FlockGpuPackMode::Fp64Ext2SlotDotGpu as u32, 9);

        assert_eq!(size_of::<FlockBlake3Input>(), 112);
        assert_eq!(align_of::<FlockBlake3Input>(), 8);
        assert_eq!(offset_of!(FlockBlake3Input, cv), 0);
        assert_eq!(offset_of!(FlockBlake3Input, m), 32);
        assert_eq!(offset_of!(FlockBlake3Input, counter), 96);
        assert_eq!(offset_of!(FlockBlake3Input, block_len), 104);
        assert_eq!(offset_of!(FlockBlake3Input, flags), 108);
        assert_eq!(size_of::<FlockKeccakInput>(), 200);
        assert_eq!(align_of::<FlockKeccakInput>(), 8);
        assert_eq!(offset_of!(FlockKeccakInput, state), 0);
        if size_of::<usize>() == 8 {
            assert_eq!(size_of::<FlockGpuPackTableInput>(), 48);
        }
    }

    #[test]
    fn error_message_decoding_handles_nul_termination() {
        let mut buf = [0 as c_char; FLOCK_ERR_MSG_LEN];
        for (dst, &b) in buf.iter_mut().zip(b"cuda OOM") {
            *dst = b as c_char;
        }
        assert_eq!(cstr_buf_to_string(&buf), "cuda OOM");
    }
}
