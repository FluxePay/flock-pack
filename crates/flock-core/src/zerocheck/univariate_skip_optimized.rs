//! Round-1 prover message — fully optimized (shift_reduce + extract_c, scalar).
//!
//! Scalar Rust implementation (no NEON). Three layered optimizations on top of
//! the [`super::round1_extract_c`] scaffold:
//!
//! 1. **Geometric small-eq + shift_reduce inner** (3 inner-most rest-dims).
//!    Protocol fixes the three small challenges to
//!    `r[k_skip..k_skip+3] = φ_8([0xF7, 0x53, 0xB5])`, which makes
//!    `eq_small[K] = C_s · α^K` (geometric in α, the AES root in GHASH).
//!    The shift_reduce trick computes
//!    `Σ_K eq_small[K] · φ_8(y_K)  =  C_s · φ_8(reduce(Σ_K y_K << K))`,
//!    replacing 8 F128 mults per lane with 8 u16 XOR-shifts + one F_8
//!    reduction.
//!
//! 2. **Geometric medium-eq + convert table** (4 next rest-dims).
//!    Protocol fixes the four medium challenges to
//!    `β_i = γ^{2^{i-1}} / (1 + γ^{2^{i-1}})`, which makes
//!    `eq_med[b] = γ^b / D` for `D = ∏(1+γ^{2^{i-1}})`.
//!    Precomputed table `convert[b][v] = γ^b · φ_8(v)` (64 KB) reduces the
//!    per-lane medium-eq sum from 16 F128 mults to 16 lookups + 16 XORs.
//!
//! 3. **D⁻¹ absorbed into eq_lo.**
//!    Pre-scale `eq_lo[i] ← eq_lo[i] · D⁻¹` once before the loop; this cancels
//!    the `1/D` from the medium-eq factorization, leaving only the `C_s`
//!    factor in the relative output scaling.
//!
//! Net output relationship vs the naive / structural versions:
//!   `C_s · (res_AB[i] + res_C_lifted[i])  ==  naive_p_ab[i] + naive_p_c[i]`
//! with `C_s = φ_8(0x1C)`.
//!
//! This variant is hardcoded for `k_skip = 6` (ell=64, n_chunks=8, N_INNER=7).

use std::sync::OnceLock;

use rayon::prelude::{IntoParallelIterator, ParallelIterator};
#[cfg(all(test, target_arch = "aarch64"))]
use {
    crate::zerocheck::univariate_skip_optimized::kernels::aarch64::{
        bit_transpose_64bytes_neon, shift_reduce_inner_ab_fused_neon, shift_reduce_inner_ab_neon,
    },
    crate::zerocheck::univariate_skip_optimized::kernels::bit_transpose_64bytes_scalar,
};

#[cfg(all(
    test,
    any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "gfni")
    )
))]
use crate::zerocheck::univariate_skip_optimized::kernels::shift_reduce_inner_ab_scalar;
#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "gfni",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
use crate::zerocheck::univariate_skip_optimized::kernels::x86_64::shift_reduce_inner_ab_x86_avx512;
#[cfg(all(test, target_arch = "x86_64", target_feature = "gfni"))]
use crate::zerocheck::univariate_skip_optimized::kernels::x86_64::shift_reduce_inner_ab_x86_sse;
use crate::{
    field::{F8, F128, PHI_8_TABLE, mul_by_x, phi8},
    ntt::InvNttTableByteSingleGf8,
    zerocheck::{
        PaddingSpec,
        univariate_skip::{SplitEqGhash, ntt_extend_f128_vec_ghash, pack_bits},
        univariate_skip_optimized::kernels::{
            accumulate_convert, bit_transpose_64bytes as kernel_bit_transpose_64bytes,
            shift_reduce_inner_ab as kernel_shift_reduce_inner_ab,
        },
    },
};
mod kernels;

// ---------------------------------------------------------------------------
// Protocol constants — fixed by the optimization design.
// ---------------------------------------------------------------------------

/// Number of variables folded in round 1 for the shift_reduce variant.
pub const K_SKIP: usize = 6;
const ELL: usize = 64;
const N_CHUNKS: usize = 8;
/// Total inner-most dims absorbed by the optimization: 3 small + 4 medium.
const N_INNER: usize = 7;

/// log2 of the round-1 kernel's window, `2^(K_SKIP + N_INNER)` = 8192 bits.
/// On a multi-run spec it reads each window up to its highest useful bit
/// ([`build_b_med_counts`]), so a declared-zero run inside the data is read
/// unless it covers whole windows: it must be honestly zero, or
/// window-aligned.
pub const ROUND1_WINDOW_LOG: usize = K_SKIP + N_INNER;
const N_MEDIUM: usize = 4;

/// The three small-eq challenges (as F_8 values, then embedded via φ_8).
/// Choosing these specific values is what makes `eq_small[K] = C_s · α^K`.
///
/// **Soundness dependency.** These three constants — together with the
/// four medium constants returned by [`medium_challenges_ghash`] — must be
/// **F₂-linearly independent** in F₁₂₈. Zerocheck soundness relies on this
/// (a witness aligned with the friendly subspace would otherwise let the
/// prover cancel the univariate round message), and so does Ligerito's L0 list-collapse
/// argument (the SZ bound `(m−7)/|F|` for MLE collisions at `r` requires
/// the seven friendly coords to span a 7-dim F₂-subspace). Asserted by
/// `tests::friendly_challenges_f2_independent`.
pub const SMALL_CHAL_F8: [u8; 3] = [0xF7, 0x53, 0xB5];

/// `C_s` as an F_8 value. Verified empirically by the C++ project.
pub const C_S_F8: u8 = 0x1C;

/// The constant `C_s = φ_8(0x1C) ∈ F_{2^128}` — the relative scaling factor
/// between this optimized output and the naive output.
pub fn c_s_f128() -> F128 {
    phi8(F8(C_S_F8))
}

/// The three F_128 small challenges (embeddings of [`SMALL_CHAL_F8`]) — caller
/// must place these at `r[k_skip..k_skip+3]` for the naive cross-check to
/// produce a result related to the optimized output by exactly `C_s`.
pub fn small_challenges_ghash() -> [F128; 3] {
    [
        phi8(F8(SMALL_CHAL_F8[0])),
        phi8(F8(SMALL_CHAL_F8[1])),
        phi8(F8(SMALL_CHAL_F8[2])),
    ]
}

/// The four F_128 medium challenges `β_i = γ^{2^{i-1}} / (1 + γ^{2^{i-1}})`.
/// Caller must place these at `r[k_skip+3..k_skip+7]` for the naive
/// cross-check.
pub fn medium_challenges_ghash() -> [F128; 4] {
    let g1 = F128 {
        lo: 1u64 << 1,
        hi: 0,
    }; // γ^1
    let g2 = F128 {
        lo: 1u64 << 2,
        hi: 0,
    }; // γ^2
    let g4 = F128 {
        lo: 1u64 << 4,
        hi: 0,
    }; // γ^4
    let g8 = F128 {
        lo: 1u64 << 8,
        hi: 0,
    }; // γ^8
    [
        g1 * (F128::ONE + g1).inv(),
        g2 * (F128::ONE + g2).inv(),
        g4 * (F128::ONE + g4).inv(),
        g8 * (F128::ONE + g8).inv(),
    ]
}

/// `C_2 = (1+r_2)(1+r_3)` where `r_2 = φ_8(0x53)` (= `α^2/(1+α^2)`),
/// `r_3 = φ_8(0xB5)` (= `α^4/(1+α^4)`). This is the residual small-eq
/// constant after the first small friendly bit (`b_3[0]`, indexed by
/// `r[k_skip] = φ_8(α)`) has been pulled out for the s_hat_v_c bank split:
///
/// ```text
/// eq([r[k_skip+1], r[k_skip+2]], (b_3[1], b_3[2])) = C_2 · α^{2 b_3[1] + 4 b_3[2]}
/// ```
///
/// Used in [`round1_shift_reduce_extract_c_packed_padded_with_s_hat_v`] to
/// post-scale the raw bank values into canonical `s_hat_v_c` (which
/// `ring_switch::fold_1b_rows` would produce against suffix `r[k_skip+1..m]`).
pub fn c_2_small_f128() -> F128 {
    let r_2 = phi8(F8(SMALL_CHAL_F8[1]));
    let r_3 = phi8(F8(SMALL_CHAL_F8[2]));
    (F128::ONE + r_2) * (F128::ONE + r_3)
}

/// `α⁻¹` in F_128, as a subfield-embedded F_8 element. Used to strip the
/// extra `α` factor from `s_hat_v_c`'s bank 1 (the K-odd lattice's raw
/// contribution is `α · α^{2 b_3[1] + 4 b_3[2]}`; canonical wants just
/// `α^{2 b_3[1] + 4 b_3[2]}`).
pub fn alpha_inv_f128() -> F128 {
    // α in F_8 = byte 0x02 (the polynomial generator). Its inverse is α^254;
    // F8::inv computes it via the standard extended Euclidean / power table.
    phi8(F8(0x02).inv())
}

/// `D = (1+γ)(1+γ^2)(1+γ^4)(1+γ^8)`; `D⁻¹` cancels the medium-eq normalization.
fn compute_d_inv() -> F128 {
    let g1 = F128 {
        lo: 1u64 << 1,
        hi: 0,
    };
    let g2 = F128 {
        lo: 1u64 << 2,
        hi: 0,
    };
    let g4 = F128 {
        lo: 1u64 << 4,
        hi: 0,
    };
    let g8 = F128 {
        lo: 1u64 << 8,
        hi: 0,
    };
    ((F128::ONE + g1) * (F128::ONE + g2) * (F128::ONE + g4) * (F128::ONE + g8)).inv()
}

static D_INV_CACHE: OnceLock<F128> = OnceLock::new();
fn d_inv() -> F128 {
    *D_INV_CACHE.get_or_init(compute_d_inv)
}

// ---------------------------------------------------------------------------
// Convert table: γ^b · φ_8(v) for b ∈ [0, 16), v ∈ [0, 256).
// 16 × 256 × 16 bytes = 64 KB. Computed once, cached via OnceLock.
// ---------------------------------------------------------------------------

const CONVERT_TABLE_SIZE: usize = 16 * 256;

static CONVERT_TABLE_CACHE: OnceLock<Vec<F128>> = OnceLock::new();

fn build_convert_table() -> Vec<F128> {
    let mut gamma_pow = [F128::ZERO; 16];
    gamma_pow[0] = F128::ONE;
    for b in 1..16 {
        gamma_pow[b] = mul_by_x(gamma_pow[b - 1]);
    }
    let mut table = vec![F128::ZERO; CONVERT_TABLE_SIZE];
    for b in 0..16 {
        let g_b = gamma_pow[b];
        for v in 0..256 {
            table[b * 256 + v] = g_b * PHI_8_TABLE[v];
        }
    }
    table
}

fn convert_table() -> &'static [F128] {
    CONVERT_TABLE_CACHE.get_or_init(build_convert_table)
}

#[inline]
pub fn bit_transpose_64bytes(input: &[u8; 64], output: &mut [u8; 64]) {
    kernel_bit_transpose_64bytes(input, output);
}

// ---------------------------------------------------------------------------
// Shift_reduce inner kernel (AB only — extract_c handles C separately).
//
// For one medium-position b_med and the 8 small-positions K ∈ 0..8:
//   1. Look up NTT-extended A,B at chunk `chunk_byte_base + (b_med*8 + K)*8`.
//   2. y_K[lane] = ntt_a[lane] · ntt_b[lane]  (in F_8).
//   3. acc[lane] ^= (y_K[lane] as u16) << K   (no reduction yet).
// At the end, reduce each acc[lane] back to a u8 in F_8.
//
// Output `out[lane]` is the F_8 representative of Σ_K x^K · y_K[lane] mod p.
// ---------------------------------------------------------------------------

#[cfg_attr(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "gfni")
    ),
    allow(dead_code)
)]
fn shift_reduce_inner_ab(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    chunk_byte_base: usize,
    b_med: usize,
    out: &mut [u8; 64],
    a_col: &mut [F8],
    b_col: &mut [F8],
) {
    kernel_shift_reduce_inner_ab(
        a_packed,
        b_packed,
        inv_table,
        chunk_byte_base,
        b_med,
        out,
        a_col,
        b_col,
    );
}

// ---------------------------------------------------------------------------
// Main optimized round-1 prover message.
// ---------------------------------------------------------------------------

/// Compute the round-1 prover message via the full shift_reduce + extract_c
/// optimization, in scalar Rust.
///
/// Output relative to [`super::round1_naive`]:
///   `C_s · (res_AB[i] + res_C_lifted[i]) = naive_p_ab[i] + naive_p_c[i]`
///
/// Preconditions:
/// - `k_skip == K_SKIP` (= 6)
/// - `m >= k_skip + N_INNER` (= 13)
/// - `r.len() == m`. `r[k_skip..k_skip+7]` must hold the protocol-fixed small
///   + medium constants (see [`small_challenges_ghash`] /
///   [`medium_challenges_ghash`]) for the naive cross-check to line up. Only
///   `r[k_skip+7..m]` is used internally.
/// - `inv_table.k == k_skip`.
pub fn round1_shift_reduce_extract_c(
    a: &[bool],
    b: &[bool],
    c: &[bool],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) -> (Vec<F128>, Vec<F128>) {
    assert_eq!(a.len(), 1usize << m);
    assert_eq!(b.len(), 1usize << m);
    assert_eq!(c.len(), 1usize << m);
    let a_packed = pack_bits(a);
    let b_packed = pack_bits(b);
    let c_packed = pack_bits(c);
    round1_shift_reduce_extract_c_packed(&a_packed, &b_packed, &c_packed, m, k_skip, r, inv_table)
}

// Per-worker scratch + local accumulator. ~6 KB total, stack-allocated.
struct WorkerState {
    partial_ab: [F128; ELL],
    partial_c: [F128; ELL],
    chunk_ab_bytes: [[u8; 64]; 1 << N_MEDIUM],
    chunk_c_bytes: [[u8; 64]; 1 << N_MEDIUM],
    #[cfg_attr(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(target_feature = "gfni")
        ),
        allow(dead_code)
    )]
    a_col: [F8; ELL],
    #[cfg_attr(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(target_feature = "gfni")
        ),
        allow(dead_code)
    )]
    b_col: [F8; ELL],
    local_res_ab: [F128; ELL],
    local_res_c_s: [F128; ELL],
}

impl WorkerState {
    fn new() -> Self {
        Self {
            partial_ab: [F128::ZERO; ELL],
            partial_c: [F128::ZERO; ELL],
            chunk_ab_bytes: [[0u8; 64]; 1 << N_MEDIUM],
            chunk_c_bytes: [[0u8; 64]; 1 << N_MEDIUM],
            a_col: [F8::ZERO; ELL],
            b_col: [F8::ZERO; ELL],
            local_res_ab: [F128::ZERO; ELL],
            local_res_c_s: [F128::ZERO; ELL],
        }
    }
}

/// Process one outer x_hi value: middle-loop over x_outer_lo (reset `partial_ab/c`,
/// run shift_reduce_inner + bit_transpose + convert+apply), then outer fold by
/// `eq_hi_val` into `state.local_res_ab/c_s`.
///
/// Called per-x_hi by both the parallel public function and the serial test oracle.
///
/// `within_outer_mask` and `b_med_counts` together encode the per-block padding
/// pattern (see [`PaddingSpec`]). For each x_outer, `within_hash_outer =
/// x_outer & within_outer_mask` is the position of its 8192-bit window within
/// a block, and `b_med_counts[within_hash_outer]` tells the kernel how many
/// of the 16 b_med 512-bit sub-windows are worth processing — the rest fall
/// entirely in zero padding and are skipped. Pass `within_outer_mask = 0` and
/// `b_med_counts = &[1 << N_MEDIUM]` to disable skipping.
#[inline]
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi(
    x_hi: usize,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    eq_lo_scaled: &[F128],
    eq_hi_val: F128,
    convert: &[F128],
    state: &mut WorkerState,
) {
    state.partial_ab.iter_mut().for_each(|p| *p = F128::ZERO);
    state.partial_c.iter_mut().for_each(|p| *p = F128::ZERO);

    let n_lo = n_lo_and_inner - N_INNER;

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "gfni")
    ))]
    let tower = kernels::x86_64::tower_inv_table_for(inv_table);

    for x_outer_lo in 0..big_lo_size {
        let x_outer = x_outer_lo | (x_hi << n_lo);
        let within_hash_outer = x_outer & within_outer_mask;
        let n_b_med = b_med_counts[within_hash_outer] as usize;
        if n_b_med == 0 {
            continue;
        }

        let chunk_byte_base = ((x_outer_lo << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;

        let eq_lo_val = eq_lo_scaled[x_outer_lo];

        for b_med in 0..n_b_med {
            let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(target_feature = "gfni")
            ))]
            // SAFETY: AVX2 enabled; caller asserted `a_packed`/`b_packed` lengths cover `2^m / 8`.
            unsafe {
                let tables = kernels::x86_64::Gf8TowerTablesAvx2::load();
                kernels::x86_64::shift_reduce_inner_ab_x86_avx2_with_tower(
                    a_packed.as_ptr().add(byte_base_b),
                    b_packed.as_ptr().add(byte_base_b),
                    inv_table.data_ptr(),
                    tower.as_ptr(),
                    &tables,
                    &mut state.chunk_ab_bytes[b_med],
                );
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(target_feature = "gfni")
            )))]
            shift_reduce_inner_ab(
                a_packed,
                b_packed,
                inv_table,
                chunk_byte_base,
                b_med,
                &mut state.chunk_ab_bytes[b_med],
                &mut state.a_col,
                &mut state.b_col,
            );
            let c_in: &[u8; 64] = (&c_packed[byte_base_b..byte_base_b + 64])
                .try_into()
                .expect("64 c-bytes per medium position");
            bit_transpose_64bytes(c_in, &mut state.chunk_c_bytes[b_med]);
        }

        accumulate_convert(
            &state.chunk_ab_bytes,
            &state.chunk_c_bytes,
            n_b_med,
            convert,
            eq_lo_val,
            &mut state.partial_ab,
            &mut state.partial_c,
        );
    }

    // Outer fold by eq_hi.
    for lane in 0..ELL {
        state.local_res_ab[lane] += eq_hi_val * state.partial_ab[lane];
        state.local_res_c_s[lane] += eq_hi_val * state.partial_c[lane];
    }
}

// ---------------------------------------------------------------------------
// Fusion: two-bank C accumulator that produces s_hat_v_c alongside round 1.
//
// The only structural change from `process_one_x_hi` is in the C-side inner
// loop: instead of one `cf_c` accumulator collapsing all 3 small bits, we
// keep `b_3[0]` (= bit `k_skip` of the witness, = `b_7` in ring-switch's
// packed-prefix index) as a routing dim. Two `cf_c` banks: bank 0 takes
// the K-even contributions (`v_c & 0x55`), bank 1 takes K-odd (`v_c & 0xAA`).
// By F_2-linearity of φ_8, `PHI_8(v) == PHI_8(v & 0x55) + PHI_8(v & 0xAA)`,
// so summing the two banks reconstructs the original `cf_c` → wire `res_c_s`.
//
// Per chunk-lane-b_med, this costs +1 `vld1q_u8` + +1 `veorq_u8`. Everything
// else (shift_reduce_inner_ab, bit_transpose, partial_ab/c fold, eq_hi
// outer fold) is unchanged.
// ---------------------------------------------------------------------------

/// Per-worker scratch + local accumulator for the two-bank C variant.
/// Identical to [`WorkerState`] except `partial_c` and `local_res_c_s` are
/// split into bank 0 / bank 1.
#[cfg_attr(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    ),
    allow(dead_code)
)]
struct WorkerStateWithSHatV {
    partial_ab: [F128; ELL],
    partial_c_0: [F128; ELL],
    partial_c_1: [F128; ELL],
    chunk_ab_bytes: [[u8; 64]; 1 << N_MEDIUM],
    chunk_c_bytes: [[u8; 64]; 1 << N_MEDIUM],
    #[cfg_attr(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(target_feature = "gfni")
        ),
        allow(dead_code)
    )]
    a_col: [F8; ELL],
    #[cfg_attr(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(target_feature = "gfni")
        ),
        allow(dead_code)
    )]
    b_col: [F8; ELL],
    local_res_ab: [F128; ELL],
    local_res_c_s_0: [F128; ELL],
    local_res_c_s_1: [F128; ELL],
}

#[cfg_attr(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    ),
    allow(dead_code)
)]
impl WorkerStateWithSHatV {
    /// Heap-allocate zeroed worker state outside Rayon's recursive split frames
    /// (`#[inline(never)]` prevents ThinLTO from inflating `bridge_producer_consumer` stacks).
    #[inline(never)]
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            partial_ab: [F128::ZERO; ELL],
            partial_c_0: [F128::ZERO; ELL],
            partial_c_1: [F128::ZERO; ELL],
            chunk_ab_bytes: [[0u8; 64]; 1 << N_MEDIUM],
            chunk_c_bytes: [[0u8; 64]; 1 << N_MEDIUM],
            a_col: [F8::ZERO; ELL],
            b_col: [F8::ZERO; ELL],
            local_res_ab: [F128::ZERO; ELL],
            local_res_c_s_0: [F128::ZERO; ELL],
            local_res_c_s_1: [F128::ZERO; ELL],
        })
    }
}

/// Contiguous run of live `x_outer_lo` windows within a single `x_hi` slice.
#[derive(Clone, Copy)]
struct R1Piece {
    x_hi: usize,
    lo_start: usize,
    lo_end: usize,
}

/// Partition live round-1 windows (`b_med_counts[...] > 0`) into balanced tasks
/// of roughly uniform live window count. Dead windows and dead `x_hi` blocks
/// are omitted completely; each piece stays inside one `x_hi` so the worker
/// hoists `eq_hi[x_hi]` over the piece.
fn build_r1_live_tasks(
    hi_size: usize,
    big_lo_size: usize,
    n_lo: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
) -> (Vec<R1Piece>, Vec<std::ops::Range<usize>>) {
    let mut raw_runs: Vec<R1Piece> = Vec::new();
    let mut total_live = 0usize;
    let all_nonzero = b_med_counts.iter().all(|&c| c > 0);
    if all_nonzero {
        total_live = hi_size * big_lo_size;
        raw_runs.reserve(hi_size);
        for x_hi in 0..hi_size {
            raw_runs.push(R1Piece {
                x_hi,
                lo_start: 0,
                lo_end: big_lo_size,
            });
        }
    } else {
        for x_hi in 0..hi_size {
            let hi_base = x_hi << n_lo;
            let mut lo = 0usize;
            while lo < big_lo_size {
                if b_med_counts[(lo | hi_base) & within_outer_mask] == 0 {
                    lo += 1;
                    continue;
                }
                let start = lo;
                lo += 1;
                while lo < big_lo_size && b_med_counts[(lo | hi_base) & within_outer_mask] != 0 {
                    lo += 1;
                }
                total_live += lo - start;
                raw_runs.push(R1Piece {
                    x_hi,
                    lo_start: start,
                    lo_end: lo,
                });
            }
        }
    }
    if total_live == 0 {
        return (Vec::new(), Vec::new());
    }

    let threads = rayon::current_num_threads().max(1);
    let target = (total_live / (4 * threads)).clamp(16, 256);

    let mut pieces: Vec<R1Piece> = Vec::with_capacity(raw_runs.len());
    for run in raw_runs {
        let mut cur = run.lo_start;
        while cur < run.lo_end {
            let next = (cur + target).min(run.lo_end);
            pieces.push(R1Piece {
                x_hi: run.x_hi,
                lo_start: cur,
                lo_end: next,
            });
            cur = next;
        }
    }

    let mut tasks: Vec<std::ops::Range<usize>> = Vec::new();
    let mut start = 0usize;
    let mut acc = 0usize;
    for (i, p) in pieces.iter().enumerate() {
        acc += p.lo_end - p.lo_start;
        if acc >= target {
            tasks.push(start..i + 1);
            start = i + 1;
            acc = 0;
        }
    }
    if start < pieces.len() {
        tasks.push(start..pieces.len());
    }
    (pieces, tasks)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
struct WorkerStateWideAvx2 {
    partial_ab: [kernels::x86_64::WideAccX2; ELL / 2],
    partial_c_0: [kernels::x86_64::WideAccX2; ELL / 2],
    partial_c_1: [kernels::x86_64::WideAccX2; ELL / 2],
    chunk_ab_bytes: [[u8; 64]; 1 << N_MEDIUM],
    c_pad: [[u8; 64]; 1 << N_MEDIUM],
    #[cfg(target_feature = "gfni")]
    a_col: [F8; ELL],
    #[cfg(target_feature = "gfni")]
    b_col: [F8; ELL],
    local_res_ab: [F128; ELL],
    local_res_c_s_0: [F128; ELL],
    local_res_c_s_1: [F128; ELL],
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
impl WorkerStateWideAvx2 {
    /// Heap-allocate zeroed worker state outside Rayon's recursive split frames
    /// (`#[inline(never)]` prevents ThinLTO from inflating `bridge_producer_consumer` stacks).
    #[inline(never)]
    fn new_boxed() -> Box<Self> {
        let z = kernels::x86_64::WideAccX2::zero();
        Box::new(Self {
            partial_ab: [z; ELL / 2],
            partial_c_0: [z; ELL / 2],
            partial_c_1: [z; ELL / 2],
            chunk_ab_bytes: [[0u8; 64]; 1 << N_MEDIUM],
            c_pad: [[0u8; 64]; 1 << N_MEDIUM],
            #[cfg(target_feature = "gfni")]
            a_col: [F8::ZERO; ELL],
            #[cfg(target_feature = "gfni")]
            b_col: [F8::ZERO; ELL],
            local_res_ab: [F128::ZERO; ELL],
            local_res_c_s_0: [F128::ZERO; ELL],
            local_res_c_s_1: [F128::ZERO; ELL],
        })
    }
}

/// Process one balanced task of live round-1 pieces on AVX2+VPCLMULQDQ using
/// hoisted GF(2^8) tower tables, direct bit-sliced `c_packed` two-bank folding,
/// deferred unreduced `WideAccX2` accumulation, and per-`x_hi` reduction flush.
/// Marked `#[inline(never)]` for ThinLTO stack safety inside Rayon workers.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,vpclmulqdq")]
unsafe fn process_r1_task_avx2(
    task_pieces: &[R1Piece],
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    #[cfg(not(target_feature = "gfni"))] tower_ptr: *const u8,
    eq_lo_scaled: &[F128],
    eq_hi: &[F128],
    state: &mut WorkerStateWideAvx2,
    compute_c: bool,
    ab_pre: Option<&Round1AbPre>,
) {
    // SAFETY: cfg guarantees avx2+vpclmulqdq; callers validate all slice lengths.
    unsafe {
        #[cfg(not(target_feature = "gfni"))]
        let gf8_tables = kernels::x86_64::Gf8TowerTablesAvx2::load();
        #[cfg(not(target_feature = "gfni"))]
        let raw_base = inv_table.data_ptr();
        let a_base = a_packed.as_ptr();
        let b_base = b_packed.as_ptr();
        let c_base = c_packed.as_ptr();
        let n_lo = n_lo_and_inner - N_INNER;

        let mut active_x_hi: Option<usize> = None;

        for piece in task_pieces {
            if let Some(prev) = active_x_hi
                && prev != piece.x_hi
            {
                let eq_h = eq_hi[prev];
                kernels::x86_64::flush_wide_x2_to_res(
                    &mut state.partial_ab,
                    eq_h,
                    &mut state.local_res_ab,
                );
                if compute_c {
                    kernels::x86_64::flush_wide_x2_to_res_strided8(
                        &mut state.partial_c_0,
                        eq_h,
                        &mut state.local_res_c_s_0,
                    );
                    kernels::x86_64::flush_wide_x2_to_res_strided8(
                        &mut state.partial_c_1,
                        eq_h,
                        &mut state.local_res_c_s_1,
                    );
                }
            }
            active_x_hi = Some(piece.x_hi);
            let x_hi = piece.x_hi;
            let hi_outer = x_hi << n_lo;
            let hi_chunk_base = (x_hi << n_lo_and_inner) * N_CHUNKS;

            for x_outer_lo in piece.lo_start..piece.lo_end {
                let x_outer = x_outer_lo | hi_outer;
                let n_b_med = b_med_counts[x_outer & within_outer_mask] as usize;
                debug_assert!(n_b_med > 0 && n_b_med <= (1 << N_MEDIUM));

                let chunk_byte_base = hi_chunk_base + ((x_outer_lo << N_INNER) * N_CHUNKS);
                let eq_lo_val = *eq_lo_scaled.get_unchecked(x_outer_lo);

                if ab_pre.is_none() {
                    for b_med in 0..n_b_med {
                        let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
                        #[cfg(not(target_feature = "gfni"))]
                        kernels::x86_64::shift_reduce_inner_ab_x86_avx2_with_tower(
                            a_base.add(byte_base_b),
                            b_base.add(byte_base_b),
                            raw_base,
                            tower_ptr,
                            &gf8_tables,
                            state.chunk_ab_bytes.get_unchecked_mut(b_med),
                        );
                        #[cfg(target_feature = "gfni")]
                        shift_reduce_inner_ab(
                            a_packed,
                            b_packed,
                            inv_table,
                            chunk_byte_base,
                            b_med,
                            state.chunk_ab_bytes.get_unchecked_mut(b_med),
                            &mut state.a_col,
                            &mut state.b_col,
                        );
                    }
                }

                let ab_src = match ab_pre {
                    Some(pre) => pre.outer(x_outer),
                    None => &state.chunk_ab_bytes,
                };
                if compute_c {
                    let c_rows: &[[u8; ELL]; 1 << N_MEDIUM] = if n_b_med == (1 << N_MEDIUM) {
                        &*(c_base.add(chunk_byte_base) as *const [[u8; ELL]; 1 << N_MEDIUM])
                    } else {
                        core::ptr::copy_nonoverlapping(
                            c_base.add(chunk_byte_base),
                            state.c_pad.as_mut_ptr() as *mut u8,
                            n_b_med * ELL,
                        );
                        core::ptr::write_bytes(
                            (state.c_pad.as_mut_ptr() as *mut u8).add(n_b_med * ELL),
                            0,
                            ((1 << N_MEDIUM) - n_b_med) * ELL,
                        );
                        &state.c_pad
                    };
                    kernels::x86_64::accumulate_ab_and_c_packed_wide_x86_avx2(
                        ab_src,
                        c_rows,
                        n_b_med,
                        eq_lo_val,
                        &mut state.partial_ab,
                        &mut state.partial_c_0,
                        &mut state.partial_c_1,
                    );
                } else {
                    kernels::x86_64::accumulate_convert_ab_only_wide_x86_avx2(
                        ab_src,
                        n_b_med,
                        eq_lo_val,
                        &mut state.partial_ab,
                    );
                }
            }
        }

        if let Some(last) = active_x_hi {
            let eq_h = eq_hi[last];
            kernels::x86_64::flush_wide_x2_to_res(
                &mut state.partial_ab,
                eq_h,
                &mut state.local_res_ab,
            );
            if compute_c {
                kernels::x86_64::flush_wide_x2_to_res_strided8(
                    &mut state.partial_c_0,
                    eq_h,
                    &mut state.local_res_c_s_0,
                );
                kernels::x86_64::flush_wide_x2_to_res_strided8(
                    &mut state.partial_c_1,
                    eq_h,
                    &mut state.local_res_c_s_1,
                );
            }
        }
    }
}

/// Process one balanced task of live round-1 pieces on non-AVX2 architectures.
/// Marked `#[inline(never)]` for ThinLTO stack safety inside Rayon workers.
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
)))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn process_r1_task_generic(
    task_pieces: &[R1Piece],
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    eq_lo_scaled: &[F128],
    eq_hi: &[F128],
    convert: &[F128],
    state: &mut WorkerStateWithSHatV,
    compute_c: bool,
    ab_pre: Option<&Round1AbPre>,
) {
    let n_lo = n_lo_and_inner - N_INNER;
    let flush = |x_hi: usize, state: &mut WorkerStateWithSHatV| {
        let eq_hi_val = eq_hi[x_hi];
        for lane in 0..ELL {
            state.local_res_ab[lane] += eq_hi_val * state.partial_ab[lane];
            state.partial_ab[lane] = F128::ZERO;
        }
        if compute_c {
            for lane in 0..ELL {
                state.local_res_c_s_0[lane] += eq_hi_val * state.partial_c_0[lane];
                state.local_res_c_s_1[lane] += eq_hi_val * state.partial_c_1[lane];
                state.partial_c_0[lane] = F128::ZERO;
                state.partial_c_1[lane] = F128::ZERO;
            }
        }
    };

    let mut active_x_hi: Option<usize> = None;
    for piece in task_pieces {
        if let Some(prev) = active_x_hi
            && prev != piece.x_hi
        {
            flush(prev, state);
        }
        active_x_hi = Some(piece.x_hi);
        let x_hi = piece.x_hi;

        for x_outer_lo in piece.lo_start..piece.lo_end {
            let x_outer = x_outer_lo | (x_hi << n_lo);
            let n_b_med = b_med_counts[x_outer & within_outer_mask] as usize;
            let chunk_byte_base = ((x_outer_lo << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;
            let eq_lo_val = eq_lo_scaled[x_outer_lo];

            if n_b_med == (1 << N_MEDIUM) {
                for b_med in 0..(1 << N_MEDIUM) {
                    if ab_pre.is_none() {
                        shift_reduce_inner_ab(
                            a_packed,
                            b_packed,
                            inv_table,
                            chunk_byte_base,
                            b_med,
                            &mut state.chunk_ab_bytes[b_med],
                            &mut state.a_col,
                            &mut state.b_col,
                        );
                    }
                    if compute_c {
                        let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
                        let c_in: &[u8; 64] = (&c_packed[byte_base_b..byte_base_b + 64])
                            .try_into()
                            .expect("64 c-bytes per medium position");
                        bit_transpose_64bytes(c_in, &mut state.chunk_c_bytes[b_med]);
                    }
                }

                let ab_src = match ab_pre {
                    Some(pre) => pre.outer(x_outer),
                    None => &state.chunk_ab_bytes,
                };
                if compute_c {
                    kernels::accumulate_convert_with_s_hat_v(
                        ab_src,
                        &state.chunk_c_bytes,
                        1 << N_MEDIUM,
                        convert,
                        eq_lo_val,
                        &mut state.partial_ab,
                        &mut state.partial_c_0,
                        &mut state.partial_c_1,
                    );
                } else {
                    kernels::accumulate_convert_ab_only(
                        ab_src,
                        1 << N_MEDIUM,
                        convert,
                        eq_lo_val,
                        &mut state.partial_ab,
                    );
                }
            } else {
                for b_med in 0..n_b_med {
                    if ab_pre.is_none() {
                        shift_reduce_inner_ab(
                            a_packed,
                            b_packed,
                            inv_table,
                            chunk_byte_base,
                            b_med,
                            &mut state.chunk_ab_bytes[b_med],
                            &mut state.a_col,
                            &mut state.b_col,
                        );
                    }
                    if compute_c {
                        let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
                        let c_in: &[u8; 64] = (&c_packed[byte_base_b..byte_base_b + 64])
                            .try_into()
                            .expect("64 c-bytes per medium position");
                        bit_transpose_64bytes(c_in, &mut state.chunk_c_bytes[b_med]);
                    }
                }

                let ab_src = match ab_pre {
                    Some(pre) => pre.outer(x_outer),
                    None => &state.chunk_ab_bytes,
                };
                if compute_c {
                    kernels::accumulate_convert_with_s_hat_v(
                        ab_src,
                        &state.chunk_c_bytes,
                        n_b_med,
                        convert,
                        eq_lo_val,
                        &mut state.partial_ab,
                        &mut state.partial_c_0,
                        &mut state.partial_c_1,
                    );
                } else {
                    kernels::accumulate_convert_ab_only(
                        ab_src,
                        n_b_med,
                        convert,
                        eq_lo_val,
                        &mut state.partial_ab,
                    );
                }
            }
        }
    }
    if let Some(last) = active_x_hi {
        flush(last, state);
    }
}

/// The standard k_skip=6 inverse-NTT table, built once per process.
///
/// The AB precompute and the round-1 drain must read the same table; caching
/// also avoids rebuilding it on every prove.
pub fn cached_inv_table_k6() -> &'static InvNttTableByteSingleGf8 {
    static T: OnceLock<InvNttTableByteSingleGf8> = OnceLock::new();
    T.get_or_init(|| {
        let ntt_s = crate::ntt::AdditiveNttGf8::new(K_SKIP, F8::ZERO);
        let ntt_l = crate::ntt::AdditiveNttGf8::new(K_SKIP, F8(1u8 << K_SKIP));
        InvNttTableByteSingleGf8::new(&ntt_s, &ntt_l)
    })
}

/// One `shift_reduce_inner_ab` output block.
const AB_PRE_CHUNK: usize = 64;
/// All `b_med` blocks for one `x_outer`.
const AB_PRE_PER_OUTER: usize = (1 << N_MEDIUM) * AB_PRE_CHUNK;

/// The challenge-independent half of round 1, materialized.
///
/// `shift_reduce_inner_ab` reads only the witness and the inverse-NTT table —
/// the verifier's challenge enters round 1 solely through `eq_lo_scaled` and
/// the convert table, both owned by the drain. So the AB transform can be
/// computed before the commitment root exists, and the caller can overlap it
/// with the commit (`rayon::join` in the prover's fast paths).
///
/// Layout is `[x_outer][b_med][64]`, exactly the shape the drain reads —
/// consuming it costs a borrow, not a copy. Size is `2^(m-13)` KiB
/// (512 MiB at m = 32).
pub struct Round1AbPre {
    /// Pool-recycled backing storage, viewed as bytes. Slots for skipped
    /// `b_med` rows are UNINITIALIZED/stale: every consumer bounds its reads
    /// by the same `n_b_med` (derived from the same `PaddingSpec`), so they
    /// are never read — zero-filling 2^(m-13) KiB per prove costs more than
    /// the whole overlap saves.
    storage: Vec<F128>,
    n_outer: usize,
}

impl Round1AbPre {
    /// All `b_med` blocks for one `x_outer`.
    #[inline]
    fn outer(&self, x_outer: usize) -> &[[u8; AB_PRE_CHUNK]; 1 << N_MEDIUM] {
        debug_assert!(x_outer < self.n_outer);
        let off = x_outer * AB_PRE_PER_OUTER;
        // SAFETY: the storage holds `n_outer * AB_PRE_PER_OUTER` bytes and u8
        // has no alignment requirement; in-bounds by the debug_assert.
        unsafe {
            &*((self.storage.as_ptr() as *const u8).add(off)
                as *const [[u8; AB_PRE_CHUNK]; 1 << N_MEDIUM])
        }
    }

    pub fn len_bytes(&self) -> usize {
        self.storage.len() * core::mem::size_of::<F128>()
    }

    /// Recycle the backing storage (call after round 1 consumed the buffer).
    pub fn recycle(self) {
        crate::scratch::give_f128(self.storage);
    }
}

/// Run the challenge-independent AB transform over the whole witness.
///
/// Mirrors the prep half of round 1 exactly, including the `b_med` padding
/// skip, so the drain sees identical bytes.
pub fn precompute_round1_ab(
    a_packed: &[u8],
    b_packed: &[u8],
    m: usize,
    k_skip: usize,
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
) -> Round1AbPre {
    use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};

    assert_eq!(k_skip, K_SKIP, "precompute is k_skip=6 only");
    assert!(m >= k_skip + N_INNER);
    let n_outer = 1usize << (m - k_skip - N_INNER);
    let total = n_outer * AB_PRE_PER_OUTER;
    assert_eq!(a_packed.len(), total);
    assert_eq!(b_packed.len(), total);
    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding, m);

    debug_assert_eq!(total % core::mem::size_of::<F128>(), 0);
    let mut storage = crate::scratch::take_f128(total / core::mem::size_of::<F128>());
    // SAFETY: F128 is plain bytes; the byte view covers exactly the buffer.
    // Contents start uninitialized/stale — see the field docs for why the
    // skipped-b_med holes are sound.
    let bytes: &mut [u8] =
        unsafe { core::slice::from_raw_parts_mut(storage.as_mut_ptr() as *mut u8, total) };

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "gfni")
    ))]
    {
        let tower = kernels::x86_64::tower_inv_table_for(inv_table);
        let tower_addr = tower.as_ptr() as usize;
        let raw_addr = inv_table.data_ptr() as usize;
        bytes
            .par_chunks_mut(AB_PRE_PER_OUTER)
            .enumerate()
            .for_each(|(x_outer, out)| {
                let n_b_med = b_med_counts[x_outer & within_outer_mask] as usize;
                if n_b_med == 0 {
                    return;
                }
                let chunk_byte_base = (x_outer << N_INNER) * N_CHUNKS;
                // SAFETY: AVX2 enabled by cfg; `a_packed`/`b_packed` lengths asserted above;
                // `tower_addr` and `raw_addr` outlive the parallel loop.
                unsafe {
                    let gf8_tables = kernels::x86_64::Gf8TowerTablesAvx2::load();
                    let raw_base = raw_addr as *const u8;
                    let tower_base = tower_addr as *const u8;
                    for b_med in 0..n_b_med {
                        let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
                        let dst: &mut [u8; AB_PRE_CHUNK] = (&mut out
                            [b_med * AB_PRE_CHUNK..(b_med + 1) * AB_PRE_CHUNK])
                            .try_into()
                            .expect("AB_PRE_CHUNK bytes");
                        kernels::x86_64::shift_reduce_inner_ab_x86_avx2_with_tower(
                            a_packed.as_ptr().add(byte_base_b),
                            b_packed.as_ptr().add(byte_base_b),
                            raw_base,
                            tower_base,
                            &gf8_tables,
                            dst,
                        );
                    }
                }
            });
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "gfni")
    )))]
    bytes
        .par_chunks_mut(AB_PRE_PER_OUTER)
        .enumerate()
        .for_each(|(x_outer, out)| {
            let within_hash_outer = x_outer & within_outer_mask;
            let n_b_med = b_med_counts[within_hash_outer] as usize;
            if n_b_med == 0 {
                return;
            }
            let chunk_byte_base = (x_outer << N_INNER) * N_CHUNKS;
            let mut a_col = [F8::ZERO; ELL];
            let mut b_col = [F8::ZERO; ELL];
            for b_med in 0..n_b_med {
                let dst: &mut [u8; AB_PRE_CHUNK] = (&mut out
                    [b_med * AB_PRE_CHUNK..(b_med + 1) * AB_PRE_CHUNK])
                    .try_into()
                    .expect("AB_PRE_CHUNK bytes");
                kernels::shift_reduce_inner_ab(
                    a_packed,
                    b_packed,
                    inv_table,
                    chunk_byte_base,
                    b_med,
                    dst,
                    &mut a_col,
                    &mut b_col,
                );
            }
        });

    Round1AbPre { storage, n_outer }
}

/// Build the `b_med_counts` table from a [`PaddingSpec`] for use by
/// [`process_one_x_hi`].
///
/// Returns `(within_outer_mask, b_med_counts)`:
///   - `within_outer_mask` masks `x_outer` to the bits identifying the
///     window (within-block bits on the single-run fast path; all outer bits
///     on the general run-list path).
///   - `b_med_counts[w]` is how many of the 16 b_med 512-bit sub-windows of
///     window `w` we should process. Entries past the useful prefix are 0
///     (full skip) — kernels just `continue` past those x_outer_lo iterations.
fn build_b_med_counts(padding: &PaddingSpec, m: usize) -> (usize, Vec<u8>) {
    const STRIDE: usize = 1 << (K_SKIP + N_INNER); // 8192 bits per within-window
    const B_MED_WINDOW: usize = 1 << (K_SKIP + 3); // 512 bits per b_med
    const N_B_MED_MAX: usize = 1 << N_MEDIUM;

    // Single-run fast path: the block structure is periodic, so one count per
    // within-block window suffices (byte-identical to the pre-run-list code;
    // the trailing gap, if any, is classified periodically — sound because
    // gap bits are honestly zero, like all padding).
    if let Some(run) = padding.as_single_run() {
        // For k_log < K_SKIP + N_INNER (= 13) the within-window granularity is
        // coarser than the block itself — skipping at this granularity would be
        // incorrect, so we fall back to "no skip". All hash modules use
        // k_log ∈ {14, 15, 16}.
        if run.k_log < K_SKIP + N_INNER {
            return (0, vec![N_B_MED_MAX as u8]);
        }
        let within_outer_bits = run.k_log - K_SKIP - N_INNER;
        let within_outer_count = 1usize << within_outer_bits;
        let within_outer_mask = within_outer_count - 1;
        let useful = run.useful_bits_per_block;
        let counts: Vec<u8> = (0..within_outer_count)
            .map(|w| {
                let block_start = w * STRIDE;
                if block_start >= useful {
                    0u8
                } else {
                    let bits_left = useful - block_start;
                    let processed = bits_left.div_ceil(B_MED_WINDOW);
                    processed.min(N_B_MED_MAX) as u8
                }
            })
            .collect();
        return (within_outer_mask, counts);
    }

    // General run-list path (the multi-table slot schedule — the union
    // prove path reaches it): one count per window over the whole domain, computed
    // from the useful intervals; the mask covers all outer bits. A window's
    // count reaches up to its highest useful bit — all-padding sub-windows
    // below that are processed anyway (contributing zero), which keeps the
    // per-window prefix contract of `process_one_x_hi`.
    assert!(
        padding.covered_bits() <= 1usize << m,
        "PaddingSpec covers {} bits but the domain has only 2^{m}",
        padding.covered_bits()
    );
    let n_windows = 1usize << (m - K_SKIP - N_INNER);
    let mut counts = vec![0u8; n_windows];
    for (start, end) in padding.useful_intervals() {
        for (w, count) in counts
            .iter_mut()
            .enumerate()
            .take((end - 1) / STRIDE + 1)
            .skip(start / STRIDE)
        {
            let covered = end.min((w + 1) * STRIDE) - w * STRIDE;
            *count = (*count).max(covered.div_ceil(B_MED_WINDOW).min(N_B_MED_MAX) as u8);
        }
    }
    (n_windows - 1, counts)
}

/// Packed-input variant of [`round1_shift_reduce_extract_c`]. **Parallel by
/// default** via rayon — the outer x_hi loop is distributed across workers,
/// each with its own scratch + local accumulator. Reduction is a per-lane
/// F128 XOR across workers (commutative + associative).
///
/// To run single-threaded for debugging, set `RAYON_NUM_THREADS=1`.
pub fn round1_shift_reduce_extract_c_packed(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) -> (Vec<F128>, Vec<F128>) {
    round1_shift_reduce_extract_c_packed_padded(
        a_packed,
        b_packed,
        c_packed,
        m,
        k_skip,
        r,
        inv_table,
        &PaddingSpec::dense(m),
    )
}

/// Padding-aware variant of [`round1_shift_reduce_extract_c_packed`]. Skips
/// 512-bit b_med sub-windows that fall entirely in the zero padding of every
/// witness block per `padding`. Output is byte-identical to the dense path
/// when the padding bits are honestly zero.
pub fn round1_shift_reduce_extract_c_packed_padded(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>) {
    assert_eq!(k_skip, K_SKIP, "optimized variant is k_skip=6 only");
    assert!(
        m >= k_skip + N_INNER,
        "m must be ≥ k_skip + N_INNER ({}) for the shift_reduce optimization",
        k_skip + N_INNER
    );
    let total_bytes = (1usize << m) / 8;
    assert_eq!(a_packed.len(), total_bytes);
    assert_eq!(b_packed.len(), total_bytes);
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let eq = SplitEqGhash::new(&r[k_skip + N_INNER..]);
    let big_lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;
    let n_lo_and_inner = eq.n_lo + N_INNER;

    let d_inv_val = d_inv();
    let eq_lo_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_inv_val).collect();
    let convert = convert_table();
    let eq_hi = &eq.hi;

    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding, m);

    // Parallel fold: each worker accumulates a subset of x_hi values into its
    // own WorkerState. Reduce step combines the per-worker `local_res_*` by
    // per-lane F128 XOR.
    let (res_ab, res_c_s) = (0..hi_size)
        .into_par_iter()
        .fold(WorkerState::new, |mut state, x_hi| {
            let eq_hi_val = eq_hi[x_hi];
            process_one_x_hi(
                x_hi,
                big_lo_size,
                n_lo_and_inner,
                within_outer_mask,
                &b_med_counts,
                a_packed,
                b_packed,
                c_packed,
                inv_table,
                &eq_lo_scaled,
                eq_hi_val,
                convert,
                &mut state,
            );
            state
        })
        .map(|s| (s.local_res_ab, s.local_res_c_s))
        .reduce(
            || ([F128::ZERO; ELL], [F128::ZERO; ELL]),
            |(mut ab1, mut c1), (ab2, c2)| {
                for i in 0..ELL {
                    ab1[i] += ab2[i];
                    c1[i] += c2[i];
                }
                (ab1, c1)
            },
        );

    let res_c_lifted = ntt_extend_f128_vec_ghash(&res_c_s, inv_table);
    (res_ab.to_vec(), res_c_lifted)
}

/// Same as [`round1_shift_reduce_extract_c_packed_padded`] but **also returns
/// `s_hat_v_c`** — the length-128 vector ring-switch would otherwise produce
/// via `fold_1b_rows` for the c-claim's PCS opening at suffix `r[k_skip+1..m]`.
///
/// The wire output `(res_ab, res_c_lifted)` is byte-identical to
/// [`round1_shift_reduce_extract_c_packed_padded`] — same eq weights, same
/// `C_s` drop convention. `s_hat_v_c` is returned in **canonical form**
/// (matches `fold_1b_rows`), with the residual `C_2` and `α⁻¹` scaling
/// applied internally so the caller can feed it straight into
/// `pcs::ring_switch::prove_batched_padded_with_precomputed`.
///
/// Cost vs the original: per chunk-lane-`b_med`, +1 `vld1q_u8` + +1 `veorq_u8`
/// (the bank-split convert lookup). bit_transpose, shift_reduce, eq folds
/// are unchanged. See module-level docs for the F_2-linearity argument that
/// makes `s_hat_v_c[(λ, 0)] + s_hat_v_c[(λ, 1)] · α == res_c_s_opt[λ]`.
/// Round-1 C banks computed as a multilinear fold of the lincheck stripe.
///
/// The C side of round 1 is linear in the witness (C = I in the fast BLAKE3
/// setup, so ĉ = ẑ), which means its two per-lane banks are multilinear
/// evaluations and never needed the bit-transpose + convert-table machinery
/// the quadratic AB side needs. Fold the lincheck stripe -- a buffer the
/// prover already builds -- over the non-kept dims at the round-1 eq point:
///
///   - dims `k_log..m` (outer): [`crate::lincheck::partial_fold_packed_z_fast_padded`]
///     with `eq_outer = build_eq(r[k_log..])`, the same O(witness) pass shape
///     lincheck itself uses;
///   - dims `7..k_log`: plain multilinear folds at `r[dim]` (this covers the
///     top window bit(s), the four pinned medium dims -- whose true eq weights
///     ARE `γ^b/D`, the identity the convert table hardcodes -- and small dims
///     7..8);
///   - dim 6 is kept: it is the bank parity;
///   - dims 0..6 are kept: they are the ELL = 64 λ lanes.
///
/// Bank constants from the geometric small-eq identity `eq₃(K) = C_s·α^K`:
/// folding dims 7..8 gives `Y_p = (C_s / eq(r₆, p)) · bank_p`, so
/// `bank_p = eq(r₆, p) · C_s⁻¹ · Y_p` with `C_s = eq₃(0) = (1+r₆)(1+r₇)(1+r₈)`
/// computed directly from `r` (no reliance on the pinned-value constants).
///
/// Returns `(bank0, bank1)` bit-identical to the drain's
/// `(res_c_s_0, res_c_s_1)` -- asserted by
/// `stripe_c_banks_match_drain_banks`.
pub fn round1_c_banks_from_stripe(
    z_stripe: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
    r: &[F128],
) -> ([F128; ELL], [F128; ELL]) {
    assert_eq!(r.len(), m);
    assert!(
        k_log >= K_SKIP + 1 + 2,
        "need the parity dim + small dims in-block"
    );
    assert!(m - k_log >= 3, "stripe fold needs n_outer >= 8");

    // 1. The one O(witness) pass: fold the outer dims.
    let eq_outer = super::univariate_skip::build_eq(&r[k_log..]);
    // The tiled NEON dispatcher, not the portable fallback: at k_log = 14 the
    // portable kernel's length-k accumulator is 256 KiB -- twice M1's L1D --
    // so every accumulate becomes an L2 round trip. The tiled kernels keep
    // BLOCK_K = 8 accumulators in registers across a stripe sweep, which is
    // why lincheck's own fold runs this shape at roughly half the cost.
    let mut v =
        crate::lincheck::partial_fold_packed_z_best(z_stripe, m, k_log, useful_bits, &eq_outer);

    // 2. Fold dims k_log-1 down to 7 at their r values. All remaining data is
    //    tiny (<= 2^k_log F128s, halving each round).
    let mut len = 1usize << k_log;
    for dim in (7..k_log).rev() {
        let rj = r[dim];
        len >>= 1;
        for i in 0..len {
            let f0 = v[i];
            let f1 = v[i + len];
            v[i] = f0 + rj * (f0 + f1);
        }
    }
    debug_assert_eq!(len, 2 * ELL);

    // 3. Undo the fold's eq factors down to the drain's bank convention.
    let r6 = r[K_SKIP];
    let c_s = (F128::ONE + r6) * (F128::ONE + r[K_SKIP + 1]) * (F128::ONE + r[K_SKIP + 2]);
    let c_s_inv = c_s.inv();
    let k0 = (F128::ONE + r6) * c_s_inv;
    let k1 = r6 * c_s_inv;
    let mut bank0 = [F128::ZERO; ELL];
    let mut bank1 = [F128::ZERO; ELL];
    for lane in 0..ELL {
        bank0[lane] = k0 * v[lane];
        bank1[lane] = k1 * v[ELL + lane];
    }
    (bank0, bank1)
}

/// Like [`round1_c_banks_from_stripe`], but also returns the **banked**
/// `s_hat_v_c` for the direct (basis-free) PCS opening: the same middle fold
/// stopped `c_banks` word dims early, so the C claim's suffix coords
/// `r[7..7+c_banks]` stay unfolded as the bank index. Bank `e`, slice `b`:
///
///   banked[e][b] = w_b · v2[b + 128·e],  w_b = the same per-slice diagonal
///   (C_2·k0 for b < 64, C_2·α⁻¹·k1 for b ≥ 64) that maps the drain banks to
///   canonical `s_hat_v_c` — so `Σ_e eq(r[7..7+c_banks], e)·banked[e]` equals
///   the flat `s_hat_v_c` exactly (multilinearity of the fold).
///
/// Zero extra O(witness) work: the outer partial fold is shared; the banked
/// capture costs one extra `2^(7+c_banks)`-sized intermediate.
pub fn round1_c_banks_from_stripe_with_banked(
    z_stripe: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
    r: &[F128],
    c_banks: usize,
) -> ([F128; ELL], [F128; ELL], Vec<Vec<F128>>) {
    assert_eq!(r.len(), m);
    assert!(
        k_log >= K_SKIP + 1 + 2,
        "need the parity dim + small dims in-block"
    );
    assert!(m - k_log >= 3, "stripe fold needs n_outer >= 8");
    const LOG2_PACKED: usize = 7; // in-word bit dims (F_{2^128} packing)
    assert!(
        LOG2_PACKED + c_banks <= k_log,
        "banked capture needs the kept word dims in-block (7 + c ≤ k_log)"
    );

    // 1. The one O(witness) pass: fold the outer dims (shared with the
    //    bank-only variant).
    let eq_outer = super::univariate_skip::build_eq(&r[k_log..]);
    let mut v =
        crate::lincheck::partial_fold_packed_z_best(z_stripe, m, k_log, useful_bits, &eq_outer);

    // 2a. Fold the middle dims down to 7 + c_banks (kept: 7 in-word dims +
    //     the c_banks lowest suffix word dims).
    let mut len = 1usize << k_log;
    for dim in ((LOG2_PACKED + c_banks)..k_log).rev() {
        let rj = r[dim];
        len >>= 1;
        for i in 0..len {
            let f0 = v[i];
            let f1 = v[i + len];
            v[i] = f0 + rj * (f0 + f1);
        }
    }
    let v2 = &v[..1 << (LOG2_PACKED + c_banks)];

    // 2b. Canonical per-slice diagonal (identical to the flat derivation).
    let r6 = r[K_SKIP];
    let c_s = (F128::ONE + r6) * (F128::ONE + r[K_SKIP + 1]) * (F128::ONE + r[K_SKIP + 2]);
    let c_s_inv = c_s.inv();
    let k0 = (F128::ONE + r6) * c_s_inv;
    let k1 = r6 * c_s_inv;
    let _ = r; // (small-eq constants are protocol-pinned, not r-derived)
    let c_2 = c_2_small_f128();
    let c_2_alpha_inv = c_2 * alpha_inv_f128();
    let w0 = c_2 * k0;
    let w1 = c_2_alpha_inv * k1;
    let n_banks = 1usize << c_banks;
    let mut banked = vec![vec![F128::ZERO; 2 * ELL]; n_banks];
    for (e, bank) in banked.iter_mut().enumerate() {
        let base = e << LOG2_PACKED;
        for lane in 0..ELL {
            bank[lane] = w0 * v2[base + lane];
            bank[ELL + lane] = w1 * v2[base + ELL + lane];
        }
    }

    // 3. Continue the fold over the kept word dims for the flat banks
    //    (bit-identical to the bank-only variant: same fold, same order).
    let mut len = 1usize << (LOG2_PACKED + c_banks);
    for dim in (LOG2_PACKED..(LOG2_PACKED + c_banks)).rev() {
        let rj = r[dim];
        len >>= 1;
        for i in 0..len {
            let f0 = v[i];
            let f1 = v[i + len];
            v[i] = f0 + rj * (f0 + f1);
        }
    }
    debug_assert_eq!(len, 2 * ELL);
    let mut bank0 = [F128::ZERO; ELL];
    let mut bank1 = [F128::ZERO; ELL];
    for lane in 0..ELL {
        bank0[lane] = k0 * v[lane];
        bank1[lane] = k1 * v[ELL + lane];
    }
    (bank0, bank1, banked)
}

/// The lincheck stripe handed to the stripe-C round-1 entry.
#[derive(Clone, Copy)]
pub struct StripeC<'a> {
    pub stripe: &'a [u8],
    pub k_log: usize,
    pub useful_bits: usize,
    /// When `Some(c)`, the stripe fold also captures the BANKED `s_hat_v_c`
    /// (the C claim's direct-open sufficient statistic, `2^c` banks) at no
    /// extra O(witness) cost — see
    /// [`round1_c_banks_from_stripe_with_banked`].
    pub banked_c: Option<usize>,
}

pub fn round1_shift_reduce_extract_c_packed_padded_with_s_hat_v(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>, Vec<F128>) {
    let (ab, c, s, _banked) = round1_with_s_hat_v_impl(
        a_packed, b_packed, c_packed, m, k_skip, r, inv_table, padding, None, None,
    );
    (ab, c, s)
}

/// Round 1 with the C side computed by [`round1_c_banks_from_stripe`] instead
/// of the transpose + convert-table drain. Requires `c_packed` to be the
/// witness itself (C = I), since the stripe is a repacking of z. The AB side
/// is unchanged; the drain runs AB-only and the C transpose is skipped.
#[allow(clippy::too_many_arguments)]
pub fn round1_shift_reduce_extract_c_packed_padded_with_s_hat_v_stripe_c(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    stripe_c: StripeC<'_>,
    ab_pre: Option<&Round1AbPre>,
) -> (Vec<F128>, Vec<F128>, Vec<F128>, Option<Vec<Vec<F128>>>) {
    round1_with_s_hat_v_impl(
        a_packed,
        b_packed,
        c_packed,
        m,
        k_skip,
        r,
        inv_table,
        padding,
        Some(stripe_c),
        ab_pre,
    )
}

#[allow(clippy::too_many_arguments)]
fn round1_with_s_hat_v_impl(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    stripe_c: Option<StripeC<'_>>,
    ab_pre: Option<&Round1AbPre>,
) -> (Vec<F128>, Vec<F128>, Vec<F128>, Option<Vec<Vec<F128>>>) {
    assert_eq!(k_skip, K_SKIP, "optimized variant is k_skip=6 only");
    assert!(
        m >= k_skip + N_INNER,
        "m must be ≥ k_skip + N_INNER ({}) for the shift_reduce optimization",
        k_skip + N_INNER
    );
    let total_bytes = (1usize << m) / 8;
    assert_eq!(a_packed.len(), total_bytes);
    assert_eq!(b_packed.len(), total_bytes);
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let eq = SplitEqGhash::new(&r[k_skip + N_INNER..]);
    let big_lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;
    let n_lo_and_inner = eq.n_lo + N_INNER;

    let d_inv_val = d_inv();
    let eq_lo_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_inv_val).collect();
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    )))]
    let convert = convert_table();
    let eq_hi = &eq.hi;

    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding, m);
    let (pieces, tasks) =
        build_r1_live_tasks(hi_size, big_lo_size, eq.n_lo, within_outer_mask, &b_med_counts);

    let r1_trace = std::env::var("FLOCK_ZC_TIMING").is_ok();
    let compute_c = stripe_c.is_none();

    let (res_ab, res_c_s_0, res_c_s_1) = if tasks.is_empty() {
        ([F128::ZERO; ELL], [F128::ZERO; ELL], [F128::ZERO; ELL])
    } else {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            not(target_feature = "avx512f")
        ))]
        {
            #[cfg(not(target_feature = "gfni"))]
            let tower = kernels::x86_64::tower_inv_table_for(inv_table);
            #[cfg(not(target_feature = "gfni"))]
            let tower_addr = tower.as_ptr() as usize;

            tasks
                .into_par_iter()
                .fold(WorkerStateWideAvx2::new_boxed, |mut state, t_range| {
                    // SAFETY: cfg guarantees avx2+vpclmulqdq; all slice lengths asserted above
                    // and `tower` outlives the parallel fold.
                    unsafe {
                        process_r1_task_avx2(
                            &pieces[t_range],
                            n_lo_and_inner,
                            within_outer_mask,
                            &b_med_counts,
                            a_packed,
                            b_packed,
                            c_packed,
                            inv_table,
                            #[cfg(not(target_feature = "gfni"))]
                            (tower_addr as *const u8),
                            &eq_lo_scaled,
                            eq_hi,
                            &mut state,
                            compute_c,
                            ab_pre,
                        );
                    }
                    state
                })
                .map(|s| (s.local_res_ab, s.local_res_c_s_0, s.local_res_c_s_1))
                .reduce(
                    || ([F128::ZERO; ELL], [F128::ZERO; ELL], [F128::ZERO; ELL]),
                    |(mut ab1, mut c0_1, mut c1_1), (ab2, c0_2, c1_2)| {
                        for i in 0..ELL {
                            ab1[i] += ab2[i];
                            c0_1[i] += c0_2[i];
                            c1_1[i] += c1_2[i];
                        }
                        (ab1, c0_1, c1_1)
                    },
                )
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            not(target_feature = "avx512f")
        )))]
        {
            #[cfg(target_os = "macos")]
            {
                crate::run_hetero_chunks_stateful(
                    tasks.len(),
                    WorkerStateWithSHatV::new_boxed,
                    |state, task_idx| {
                        process_r1_task_generic(
                            &pieces[tasks[task_idx].clone()],
                            n_lo_and_inner,
                            within_outer_mask,
                            &b_med_counts,
                            a_packed,
                            b_packed,
                            c_packed,
                            inv_table,
                            &eq_lo_scaled,
                            eq_hi,
                            convert,
                            state,
                            compute_c,
                            ab_pre,
                        );
                    },
                )
                .into_iter()
                .map(|s| (s.local_res_ab, s.local_res_c_s_0, s.local_res_c_s_1))
                .fold(
                    ([F128::ZERO; ELL], [F128::ZERO; ELL], [F128::ZERO; ELL]),
                    |(mut ab1, mut c0_1, mut c1_1), (ab2, c0_2, c1_2)| {
                        for i in 0..ELL {
                            ab1[i] += ab2[i];
                            c0_1[i] += c0_2[i];
                            c1_1[i] += c1_2[i];
                        }
                        (ab1, c0_1, c1_1)
                    },
                )
            }
            #[cfg(not(target_os = "macos"))]
            {
                tasks
                    .into_par_iter()
                    .fold(
                        WorkerStateWithSHatV::new_boxed,
                        |mut state, t_range| {
                            process_r1_task_generic(
                                &pieces[t_range],
                                n_lo_and_inner,
                                within_outer_mask,
                                &b_med_counts,
                                a_packed,
                                b_packed,
                                c_packed,
                                inv_table,
                                &eq_lo_scaled,
                                eq_hi,
                                convert,
                                &mut state,
                                compute_c,
                                ab_pre,
                            );
                            state
                        },
                    )
                    .map(|s| (s.local_res_ab, s.local_res_c_s_0, s.local_res_c_s_1))
                    .reduce(
                        || ([F128::ZERO; ELL], [F128::ZERO; ELL], [F128::ZERO; ELL]),
                        |(mut ab1, mut c0_1, mut c1_1), (ab2, c0_2, c1_2)| {
                            for i in 0..ELL {
                                ab1[i] += ab2[i];
                                c0_1[i] += c0_2[i];
                                c1_1[i] += c1_2[i];
                            }
                            (ab1, c0_1, c1_1)
                        },
                    )
            }
        }
    };

    // With a stripe, the C banks come from the multilinear fold; the workers
    // above ran AB-only and left their C accumulators zero.
    let mut banked_s_hat_v_c: Option<Vec<Vec<F128>>> = None;
    let (res_c_s_0, res_c_s_1) = match stripe_c {
        Some(sc) => {
            let t_fold = std::time::Instant::now();
            let banks = match sc.banked_c {
                Some(c_banks) => {
                    let (b0, b1, banked) = round1_c_banks_from_stripe_with_banked(
                        sc.stripe,
                        m,
                        sc.k_log,
                        sc.useful_bits,
                        r,
                        c_banks,
                    );
                    banked_s_hat_v_c = Some(banked);
                    (b0, b1)
                }
                None => round1_c_banks_from_stripe(sc.stripe, m, sc.k_log, sc.useful_bits, r),
            };
            if r1_trace {
                eprintln!(
                    "[zc-r1] stripe fold: {:.2} ms",
                    t_fold.elapsed().as_secs_f64() * 1e3
                );
            }
            banks
        }
        None => (res_c_s_0, res_c_s_1),
    };

    // Wire output: bank_0 + bank_1 reconstructs the original `res_c_s` (by
    // F_2-linearity of φ_8 over the masked-byte sum).
    let mut res_c_s_combined = [F128::ZERO; ELL];
    for i in 0..ELL {
        res_c_s_combined[i] = res_c_s_0[i] + res_c_s_1[i];
    }
    let res_c_lifted = ntt_extend_f128_vec_ghash(&res_c_s_combined, inv_table);

    // s_hat_v_c canonical form: apply residual C_2 (small-eq constant for
    // r[k_skip+1..k_skip+3]) and α⁻¹ (strips bank 1's extra α factor).
    let c_2 = c_2_small_f128();
    let alpha_inv = alpha_inv_f128();
    let c_2_alpha_inv = c_2 * alpha_inv;
    let mut s_hat_v_c = vec![F128::ZERO; 2 * ELL];
    for lane in 0..ELL {
        s_hat_v_c[lane] = c_2 * res_c_s_0[lane];
        s_hat_v_c[ELL + lane] = c_2_alpha_inv * res_c_s_1[lane];
    }

    (res_ab.to_vec(), res_c_lifted, s_hat_v_c, banked_s_hat_v_c)
}

/// Streaming variant of [`round1_shift_reduce_extract_c_packed_padded_with_s_hat_v`]:
/// consumes `(a, b)` in L1/L2-resident tiles via `ab_stream` (eliminating
/// `a_packed`/`b_packed` DRAM materialization) and reads `c` directly from dense
/// `q` using `dense_slots` (`BooleanDenseSlot`, height-`n_t` dense stacking).
#[allow(clippy::too_many_arguments)]
pub fn round1_shift_reduce_extract_c_streaming_with_s_hat_v<S: super::AbTileStream>(
    ab_stream: &S,
    q: &[F128],
    dense_slots: &[crate::union::BooleanDenseSlot],
    nu: usize,
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>, Vec<F128>) {
    assert_eq!(k_skip, K_SKIP, "optimized variant is k_skip=6 only");
    assert!(nu >= 8, "streaming round 1 requires nu >= 8 (2^nu >= 256 rows)");
    assert!(
        m >= k_skip + N_INNER,
        "m must be >= k_skip + N_INNER ({})",
        k_skip + N_INNER
    );
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let eq = SplitEqGhash::new(&r[k_skip + N_INNER..]);
    let big_lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;
    let lo_mask = big_lo_size - 1;

    let d_inv_val = d_inv();
    let eq_lo_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_inv_val).collect();
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    )))]
    let convert = convert_table();
    let eq_hi = &eq.hi;

    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding, m);

    // ---- 1. AB side: stream (a, b) tiles in parallel ----
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    ))]
    struct R1AbWorker {
        partial_ab: [kernels::x86_64::WideAccX2; ELL / 2],
        chunk_ab_bytes: [[u8; 64]; 1 << N_MEDIUM],
        #[cfg(target_feature = "gfni")]
        a_col: [F8; ELL],
        #[cfg(target_feature = "gfni")]
        b_col: [F8; ELL],
        local_res_ab: [F128; ELL],
        active_x_hi: Option<usize>,
    }

    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f")
    )))]
    struct R1AbWorker {
        partial_ab: [F128; ELL],
        chunk_ab_bytes: [[u8; 64]; 1 << N_MEDIUM],
        a_col: [F8; ELL],
        b_col: [F8; ELL],
        local_res_ab: [F128; ELL],
        active_x_hi: Option<usize>,
    }

    impl R1AbWorker {
        #[inline(never)]
        fn new_boxed() -> Box<Self> {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "vpclmulqdq",
                not(target_feature = "avx512f")
            ))]
            {
                Box::new(Self {
                    partial_ab: [kernels::x86_64::WideAccX2::zero(); ELL / 2],
                    chunk_ab_bytes: [[0u8; 64]; 1 << N_MEDIUM],
                    #[cfg(target_feature = "gfni")]
                    a_col: [F8::ZERO; ELL],
                    #[cfg(target_feature = "gfni")]
                    b_col: [F8::ZERO; ELL],
                    local_res_ab: [F128::ZERO; ELL],
                    active_x_hi: None,
                })
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "vpclmulqdq",
                not(target_feature = "avx512f")
            )))]
            {
                Box::new(Self {
                    partial_ab: [F128::ZERO; ELL],
                    chunk_ab_bytes: [[0u8; 64]; 1 << N_MEDIUM],
                    a_col: [F8::ZERO; ELL],
                    b_col: [F8::ZERO; ELL],
                    local_res_ab: [F128::ZERO; ELL],
                    active_x_hi: None,
                })
            }
        }

        #[inline]
        fn flush(&mut self, eq_hi: &[F128]) {
            if let Some(prev) = self.active_x_hi.take() {
                let eq_h = eq_hi[prev];
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq",
                    not(target_feature = "avx512f")
                ))]
                // SAFETY: cfg guarantees avx2+vpclmulqdq.
                unsafe {
                    kernels::x86_64::flush_wide_x2_to_res(
                        &mut self.partial_ab,
                        eq_h,
                        &mut self.local_res_ab,
                    );
                }
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq",
                    not(target_feature = "avx512f")
                )))]
                {
                    for lane in 0..ELL {
                        self.local_res_ab[lane] += eq_h * self.partial_ab[lane];
                        self.partial_ab[lane] = F128::ZERO;
                    }
                }
            }
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f"),
        not(target_feature = "gfni")
    ))]
    let tower = kernels::x86_64::tower_inv_table_for(inv_table);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "vpclmulqdq",
        not(target_feature = "avx512f"),
        not(target_feature = "gfni")
    ))]
    let tower_addr = tower.as_ptr() as usize;

    let mut ab_worker = ab_stream.stream_ab_tiles(
        R1AbWorker::new_boxed,
        |state, word_start, live_words, tile_words, a_tile, b_tile| {
            debug_assert!(word_start.is_multiple_of(64));
            debug_assert!(tile_words.is_multiple_of(64));
            debug_assert_eq!(a_tile.len(), tile_words * 16);
            debug_assert_eq!(b_tile.len(), tile_words * 16);
            let n_windows = live_words.div_ceil(64);
            for w in 0..n_windows {
                let x_outer = (word_start / 64) + w;
                let n_b_med = b_med_counts[x_outer & within_outer_mask] as usize;
                if n_b_med == 0 {
                    continue;
                }
                let x_hi = x_outer >> eq.n_lo;
                let x_outer_lo = x_outer & lo_mask;
                if state.active_x_hi != Some(x_hi) {
                    state.flush(eq_hi);
                    state.active_x_hi = Some(x_hi);
                }
                let eq_lo_val = eq_lo_scaled[x_outer_lo];
                let win_byte_base = w * 64 * 16;

                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq",
                    not(target_feature = "avx512f")
                ))]
                // SAFETY: cfg guarantees avx2+vpclmulqdq; tile_words >= n_windows * 64 so
                // `win_byte_base + n_b_med * 64 <= a_tile.len()`.
                unsafe {
                    #[cfg(not(target_feature = "gfni"))]
                    let gf8_tables = kernels::x86_64::Gf8TowerTablesAvx2::load();
                    #[cfg(not(target_feature = "gfni"))]
                    let raw_base = inv_table.data_ptr();
                    #[cfg(not(target_feature = "gfni"))]
                    let tower_ptr = tower_addr as *const u8;
                    for b_med in 0..n_b_med {
                        let byte_base_b = win_byte_base + b_med * N_CHUNKS * 8;
                        #[cfg(not(target_feature = "gfni"))]
                        kernels::x86_64::shift_reduce_inner_ab_x86_avx2_with_tower(
                            a_tile.as_ptr().add(byte_base_b),
                            b_tile.as_ptr().add(byte_base_b),
                            raw_base,
                            tower_ptr,
                            &gf8_tables,
                            state.chunk_ab_bytes.get_unchecked_mut(b_med),
                        );
                        #[cfg(target_feature = "gfni")]
                        shift_reduce_inner_ab(
                            a_tile,
                            b_tile,
                            inv_table,
                            win_byte_base,
                            b_med,
                            state.chunk_ab_bytes.get_unchecked_mut(b_med),
                            &mut state.a_col,
                            &mut state.b_col,
                        );
                    }
                    kernels::x86_64::accumulate_convert_ab_only_wide_x86_avx2(
                        &state.chunk_ab_bytes,
                        n_b_med,
                        eq_lo_val,
                        &mut state.partial_ab,
                    );
                }

                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "vpclmulqdq",
                    not(target_feature = "avx512f")
                )))]
                {
                    for b_med in 0..n_b_med {
                        shift_reduce_inner_ab(
                            a_tile,
                            b_tile,
                            inv_table,
                            win_byte_base,
                            b_med,
                            &mut state.chunk_ab_bytes[b_med],
                            &mut state.a_col,
                            &mut state.b_col,
                        );
                    }
                    kernels::accumulate_convert_ab_only(
                        &state.chunk_ab_bytes,
                        n_b_med,
                        &convert,
                        eq_lo_val,
                        &mut state.partial_ab,
                    );
                }
            }
        },
        |mut a, mut b| {
            a.flush(eq_hi);
            b.flush(eq_hi);
            for i in 0..ELL {
                a.local_res_ab[i] += b.local_res_ab[i];
            }
            a
        },
    );
    ab_worker.flush(eq_hi);
    let res_ab = ab_worker.local_res_ab;

    // ---- 2. C side: stream directly from dense q via BooleanDenseSlot ----
    let (pieces, tasks) =
        build_r1_live_tasks(hi_size, big_lo_size, eq.n_lo, within_outer_mask, &b_med_counts);

    let (res_c_s_0, res_c_s_1) = if tasks.is_empty() {
        ([F128::ZERO; ELL], [F128::ZERO; ELL])
    } else {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            not(target_feature = "avx512f")
        ))]
        {
            struct R1CWorkerAvx2 {
                partial_c_0: [kernels::x86_64::WideAccX2; ELL / 2],
                partial_c_1: [kernels::x86_64::WideAccX2; ELL / 2],
                c_pad: [[u8; 64]; 1 << N_MEDIUM],
                local_res_c_s_0: [F128; ELL],
                local_res_c_s_1: [F128; ELL],
            }
            impl R1CWorkerAvx2 {
                #[inline(never)]
                fn new_boxed() -> Box<Self> {
                    let z = kernels::x86_64::WideAccX2::zero();
                    Box::new(Self {
                        partial_c_0: [z; ELL / 2],
                        partial_c_1: [z; ELL / 2],
                        c_pad: [[0u8; 64]; 1 << N_MEDIUM],
                        local_res_c_s_0: [F128::ZERO; ELL],
                        local_res_c_s_1: [F128::ZERO; ELL],
                    })
                }
            }
            let row_mask = (1usize << nu) - 1;
            tasks
                .into_par_iter()
                .fold(R1CWorkerAvx2::new_boxed, |mut state, t_range| {
                    let mut active_x_hi: Option<usize> = None;
                    let mut slot_cur = 0usize;
                    for piece in &pieces[t_range] {
                        if let Some(prev) = active_x_hi
                            && prev != piece.x_hi
                        {
                            let eq_h = eq_hi[prev];
                            // SAFETY: cfg guarantees avx2+vpclmulqdq.
                            unsafe {
                                kernels::x86_64::flush_wide_x2_to_res_strided8(
                                    &mut state.partial_c_0,
                                    eq_h,
                                    &mut state.local_res_c_s_0,
                                );
                                kernels::x86_64::flush_wide_x2_to_res_strided8(
                                    &mut state.partial_c_1,
                                    eq_h,
                                    &mut state.local_res_c_s_1,
                                );
                            }
                        }
                        active_x_hi = Some(piece.x_hi);
                        let x_hi = piece.x_hi;
                        let hi_outer = x_hi << eq.n_lo;
                        for x_outer_lo in piece.lo_start..piece.lo_end {
                            let x_outer = x_outer_lo | hi_outer;
                            let n_b_med = b_med_counts[x_outer & within_outer_mask] as usize;
                            let word_base = x_outer * 64;
                            while slot_cur < dense_slots.len() {
                                let s = &dense_slots[slot_cur];
                                let end = s.padded_word_start + (s.used_cols << nu);
                                if word_base < end {
                                    break;
                                }
                                slot_cur += 1;
                            }
                            let Some(s) = dense_slots.get(slot_cur) else {
                                continue;
                            };
                            if word_base < s.padded_word_start {
                                continue;
                            }
                            let rel = word_base - s.padded_word_start;
                            let col = rel >> nu;
                            let row = rel & row_mask;
                            if col >= s.used_cols || row >= s.n_t {
                                continue;
                            }
                            let avail_words = (s.n_t - row).min(n_b_med * 4);
                            let q_base = s.dense_word_start + col * s.n_t + row;
                            // SAFETY: `c_pad` is 16*64 = 1024 bytes; `avail_words <= 64`,
                            // so `avail_words * 16 <= 1024`.
                            unsafe {
                                let dst = state.c_pad.as_mut_ptr() as *mut u8;
                                core::ptr::copy_nonoverlapping(
                                    q.as_ptr().add(q_base) as *const u8,
                                    dst,
                                    avail_words * 16,
                                );
                                core::ptr::write_bytes(
                                    dst.add(avail_words * 16),
                                    0,
                                    (1 << N_MEDIUM) * ELL - avail_words * 16,
                                );
                                kernels::x86_64::accumulate_c_packed_only_wide_x86_avx2(
                                    &state.c_pad,
                                    eq_lo_scaled[x_outer_lo],
                                    &mut state.partial_c_0,
                                    &mut state.partial_c_1,
                                );
                            }
                        }
                    }
                    if let Some(last) = active_x_hi {
                        let eq_h = eq_hi[last];
                        // SAFETY: cfg guarantees avx2+vpclmulqdq.
                        unsafe {
                            kernels::x86_64::flush_wide_x2_to_res_strided8(
                                &mut state.partial_c_0,
                                eq_h,
                                &mut state.local_res_c_s_0,
                            );
                            kernels::x86_64::flush_wide_x2_to_res_strided8(
                                &mut state.partial_c_1,
                                eq_h,
                                &mut state.local_res_c_s_1,
                            );
                        }
                    }
                    state
                })
                .map(|s| (s.local_res_c_s_0, s.local_res_c_s_1))
                .reduce(
                    || ([F128::ZERO; ELL], [F128::ZERO; ELL]),
                    |(mut c0_1, mut c1_1), (c0_2, c1_2)| {
                        for i in 0..ELL {
                            c0_1[i] += c0_2[i];
                            c1_1[i] += c1_2[i];
                        }
                        (c0_1, c1_1)
                    },
                )
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "vpclmulqdq",
            not(target_feature = "avx512f")
        )))]
        {
            struct R1CWorkerGeneric {
                partial_ab_dummy: [F128; ELL],
                partial_c_0: [F128; ELL],
                partial_c_1: [F128; ELL],
                zero_ab: [[u8; 64]; 1 << N_MEDIUM],
                chunk_c_bytes: [[u8; 64]; 1 << N_MEDIUM],
                c_raw: [[u8; 64]; 1 << N_MEDIUM],
                local_res_c_s_0: [F128; ELL],
                local_res_c_s_1: [F128; ELL],
            }
            impl R1CWorkerGeneric {
                #[inline(never)]
                fn new_boxed() -> Box<Self> {
                    Box::new(Self {
                        partial_ab_dummy: [F128::ZERO; ELL],
                        partial_c_0: [F128::ZERO; ELL],
                        partial_c_1: [F128::ZERO; ELL],
                        zero_ab: [[0u8; 64]; 1 << N_MEDIUM],
                        chunk_c_bytes: [[0u8; 64]; 1 << N_MEDIUM],
                        c_raw: [[0u8; 64]; 1 << N_MEDIUM],
                        local_res_c_s_0: [F128::ZERO; ELL],
                        local_res_c_s_1: [F128::ZERO; ELL],
                    })
                }
            }
            let row_mask = (1usize << nu) - 1;
            tasks
                .into_par_iter()
                .fold(R1CWorkerGeneric::new_boxed, |mut state, t_range| {
                    let mut active_x_hi: Option<usize> = None;
                    let mut slot_cur = 0usize;
                    let flush = |x_hi: usize, state: &mut R1CWorkerGeneric| {
                        let eq_h = eq_hi[x_hi];
                        for lane in 0..ELL {
                            state.local_res_c_s_0[lane] += eq_h * state.partial_c_0[lane];
                            state.local_res_c_s_1[lane] += eq_h * state.partial_c_1[lane];
                            state.partial_c_0[lane] = F128::ZERO;
                            state.partial_c_1[lane] = F128::ZERO;
                        }
                    };
                    for piece in &pieces[t_range] {
                        if let Some(prev) = active_x_hi
                            && prev != piece.x_hi
                        {
                            flush(prev, &mut state);
                        }
                        active_x_hi = Some(piece.x_hi);
                        let x_hi = piece.x_hi;
                        let hi_outer = x_hi << eq.n_lo;
                        for x_outer_lo in piece.lo_start..piece.lo_end {
                            let x_outer = x_outer_lo | hi_outer;
                            let n_b_med = b_med_counts[x_outer & within_outer_mask] as usize;
                            let word_base = x_outer * 64;
                            while slot_cur < dense_slots.len() {
                                let s = &dense_slots[slot_cur];
                                let end = s.padded_word_start + (s.used_cols << nu);
                                if word_base < end {
                                    break;
                                }
                                slot_cur += 1;
                            }
                            let Some(s) = dense_slots.get(slot_cur) else {
                                continue;
                            };
                            if word_base < s.padded_word_start {
                                continue;
                            }
                            let rel = word_base - s.padded_word_start;
                            let col = rel >> nu;
                            let row = rel & row_mask;
                            if col >= s.used_cols || row >= s.n_t {
                                continue;
                            }
                            let avail_words = (s.n_t - row).min(n_b_med * 4);
                            let q_base = s.dense_word_start + col * s.n_t + row;
                            // SAFETY: `c_raw` has 16 * 64 = 1024 bytes.
                            unsafe {
                                let dst = state.c_raw.as_mut_ptr() as *mut u8;
                                core::ptr::copy_nonoverlapping(
                                    q.as_ptr().add(q_base) as *const u8,
                                    dst,
                                    avail_words * 16,
                                );
                                core::ptr::write_bytes(
                                    dst.add(avail_words * 16),
                                    0,
                                    n_b_med * 64 - avail_words * 16,
                                );
                            }
                            for b_med in 0..n_b_med {
                                kernels::bit_transpose_64bytes(
                                    &state.c_raw[b_med],
                                    &mut state.chunk_c_bytes[b_med],
                                );
                            }
                            kernels::accumulate_convert_with_s_hat_v(
                                &state.zero_ab,
                                &state.chunk_c_bytes,
                                n_b_med,
                                &convert,
                                eq_lo_scaled[x_outer_lo],
                                &mut state.partial_ab_dummy,
                                &mut state.partial_c_0,
                                &mut state.partial_c_1,
                            );
                        }
                    }
                    if let Some(last) = active_x_hi {
                        flush(last, &mut state);
                    }
                    state
                })
                .map(|s| (s.local_res_c_s_0, s.local_res_c_s_1))
                .reduce(
                    || ([F128::ZERO; ELL], [F128::ZERO; ELL]),
                    |(mut c0_1, mut c1_1), (c0_2, c1_2)| {
                        for i in 0..ELL {
                            c0_1[i] += c0_2[i];
                            c1_1[i] += c1_2[i];
                        }
                        (c0_1, c1_1)
                    },
                )
        }
    };

    let mut res_c_s_combined = [F128::ZERO; ELL];
    for i in 0..ELL {
        res_c_s_combined[i] = res_c_s_0[i] + res_c_s_1[i];
    }
    let res_c_lifted = ntt_extend_f128_vec_ghash(&res_c_s_combined, inv_table);

    let c_2 = c_2_small_f128();
    let alpha_inv = alpha_inv_f128();
    let c_2_alpha_inv = c_2 * alpha_inv;
    let mut s_hat_v_c = vec![F128::ZERO; 2 * ELL];
    for lane in 0..ELL {
        s_hat_v_c[lane] = c_2 * res_c_s_0[lane];
        s_hat_v_c[ELL + lane] = c_2_alpha_inv * res_c_s_1[lane];
    }

    (res_ab.to_vec(), res_c_lifted, s_hat_v_c)
}

/// Serial reference — same I/O as [`round1_shift_reduce_extract_c_packed`],
/// no rayon. Kept under `#[cfg(test)]` as the cross-check oracle for the
/// parallel version: future "optimizations" to the parallel path must still
/// produce identical output to this straight-line loop.
#[cfg(test)]
fn round1_shift_reduce_extract_c_packed_serial(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) -> (Vec<F128>, Vec<F128>) {
    assert_eq!(k_skip, K_SKIP);
    assert!(m >= k_skip + N_INNER);
    let total_bytes = (1usize << m) / 8;
    assert_eq!(a_packed.len(), total_bytes);
    assert_eq!(b_packed.len(), total_bytes);
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let eq = SplitEqGhash::new(&r[k_skip + N_INNER..]);
    let big_lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;
    let n_lo_and_inner = eq.n_lo + N_INNER;

    let d_inv_val = d_inv();
    let eq_lo_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_inv_val).collect();
    let convert = convert_table();

    let (within_outer_mask, b_med_counts) = build_b_med_counts(&PaddingSpec::dense(m), m);

    let mut state = WorkerState::new();
    for x_hi in 0..hi_size {
        process_one_x_hi(
            x_hi,
            big_lo_size,
            n_lo_and_inner,
            within_outer_mask,
            &b_med_counts,
            a_packed,
            b_packed,
            c_packed,
            inv_table,
            &eq_lo_scaled,
            eq.hi[x_hi],
            convert,
            &mut state,
        );
    }

    let res_c_lifted = ntt_extend_f128_vec_ghash(&state.local_res_c_s, inv_table);
    (state.local_res_ab.to_vec(), res_c_lifted)
}

#[cfg(test)]
mod tests {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "gfni")
    ))]
    use crate::zerocheck::univariate_skip_optimized::N_CHUNKS;
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "gfni")
    ))]
    use crate::zerocheck::univariate_skip_optimized::shift_reduce_inner_ab_scalar;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "gfni",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ))]
    use crate::zerocheck::univariate_skip_optimized::shift_reduce_inner_ab_x86_avx512;
    #[cfg(all(target_arch = "x86_64", target_feature = "gfni"))]
    use crate::zerocheck::univariate_skip_optimized::shift_reduce_inner_ab_x86_sse;
    use crate::zerocheck::univariate_skip_optimized::{
        StripeC, alpha_inv_f128, c_2_small_f128, ntt_extend_f128_vec_ghash, precompute_round1_ab,
        round1_c_banks_from_stripe, round1_c_banks_from_stripe_with_banked,
        round1_shift_reduce_extract_c_packed_padded_with_s_hat_v_stripe_c,
    };
    #[cfg(target_arch = "aarch64")]
    use crate::zerocheck::univariate_skip_optimized::{
        bit_transpose_64bytes_neon, bit_transpose_64bytes_scalar, shift_reduce_inner_ab_fused_neon,
        shift_reduce_inner_ab_neon,
    };
    use crate::{
        ntt::AdditiveNttGf8,
        test_rng::Rng,
        zerocheck::{
            PaddingSpec,
            univariate_skip::{pack_bits, round1_extract_c_packed_with_s_hat_v, round1_naive},
            univariate_skip_optimized::{
                ELL, F8, F128, InvNttTableByteSingleGf8, K_SKIP, N_INNER, PHI_8_TABLE,
                SMALL_CHAL_F8, c_s_f128, convert_table, d_inv, medium_challenges_ghash, mul_by_x,
                phi8, round1_shift_reduce_extract_c, round1_shift_reduce_extract_c_packed,
                round1_shift_reduce_extract_c_packed_padded,
                round1_shift_reduce_extract_c_packed_padded_with_s_hat_v,
                round1_shift_reduce_extract_c_packed_serial, small_challenges_ghash,
            },
        },
    };
    /// **Soundness assumption.** Zerocheck and the Ligerito PCS opening at
    /// L0 both depend on the seven "friendly" constants — three small
    /// (`φ_8(SMALL_CHAL_F8[k])`, k ∈ 0..3) and four medium
    /// (`γ^{2^i}/(1+γ^{2^i})`, i ∈ 0..4) — being **F₂-linearly independent**
    /// in F₁₂₈.
    ///
    /// Zerocheck needs this so that the prover's univariate round message can't be
    /// trivially canceled by a malicious witness aligned with the friendly
    /// subspace. Ligerito's L0 list-collapse argument (which leans on the
    /// zerocheck `(r, v)` claim as an OOD-equivalent) also depends on it
    /// — see the soundness writeup. If any subset of these seven values is
    /// F₂-dependent, the SZ bound `(m−7)/|F|` for collisions between
    /// distinct candidate codewords' MLEs at `r` no longer holds, and a
    /// cheating prover could engineer their witness so two candidates'
    /// MLEs agree at the friendly point with probability 1.
    ///
    /// The check: form the 7×128 binary matrix whose rows are the bit
    /// representations of the seven constants, Gauss-eliminate over F₂,
    /// assert rank = 7.
    #[test]
    fn friendly_challenges_f2_independent() {
        // Pack each F₁₂₈ element into a u128 (lo, hi → 128 bits).
        let mut basis: Vec<u128> = small_challenges_ghash()
            .iter()
            .chain(medium_challenges_ghash().iter())
            .map(|f| ((f.hi as u128) << 64) | (f.lo as u128))
            .collect();
        assert_eq!(
            basis.len(),
            7,
            "expected 3 small + 4 medium friendly values"
        );

        // Row-reduce over F₂. For each column from MSB to LSB, find a row
        // with that bit set (a pivot), swap it into place, and XOR it into
        // every other row to clear that column. Final rank = number of
        // pivots placed.
        let mut rank = 0usize;
        for col in (0..128).rev() {
            let mask = 1u128 << col;
            let pivot = (rank..basis.len()).find(|&i| basis[i] & mask != 0);
            if let Some(p) = pivot {
                basis.swap(rank, p);
                for i in 0..basis.len() {
                    if i != rank && basis[i] & mask != 0 {
                        basis[i] ^= basis[rank];
                    }
                }
                rank += 1;
            }
        }
        assert_eq!(
            rank, 7,
            "friendly challenges must be F₂-linearly independent in F₁₂₈; \
             zerocheck and Ligerito L0 soundness depend on it"
        );
    }

    /// Build the full `r` vector with the protocol-fixed constants in the
    /// small/medium slots. Only `r[k_skip + N_INNER..]` is the actual
    /// randomness fed to the optimized univariate round message.
    fn build_protocol_r(m: usize, outer: &[F128]) -> Vec<F128> {
        assert_eq!(outer.len(), m - K_SKIP - N_INNER);
        let mut r = vec![F128::ZERO; m];
        // r[0..K_SKIP]: not used by either function — can be anything.
        for (i, &small) in small_challenges_ghash().iter().enumerate() {
            r[K_SKIP + i] = small;
        }
        for (i, &med) in medium_challenges_ghash().iter().enumerate() {
            r[K_SKIP + 3 + i] = med;
        }
        for (i, &x) in outer.iter().enumerate() {
            r[K_SKIP + N_INNER + i] = x;
        }
        r
    }

    fn make_inv_table() -> InvNttTableByteSingleGf8 {
        let ntt_s = AdditiveNttGf8::new(K_SKIP, F8::ZERO);
        let ntt_l = AdditiveNttGf8::new(K_SKIP, F8(1u8 << K_SKIP));
        InvNttTableByteSingleGf8::new(&ntt_s, &ntt_l)
    }

    #[test]
    fn output_shape() {
        let m = 14;
        let mut rng = Rng::new(1);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        let c = rng.bits(1 << m);
        let outer = rng.f128_vec(m - K_SKIP - N_INNER);
        let r = build_protocol_r(m, &outer);
        let table = make_inv_table();

        let (ab, c_l) = round1_shift_reduce_extract_c(&a, &b, &c, m, K_SKIP, &r, &table);
        assert_eq!(ab.len(), ELL);
        assert_eq!(c_l.len(), ELL);
    }

    #[test]
    fn deterministic() {
        let m = 14;
        let mut rng = Rng::new(2);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        let c = rng.bits(1 << m);
        let outer = rng.f128_vec(m - K_SKIP - N_INNER);
        let r = build_protocol_r(m, &outer);
        let table = make_inv_table();

        let out1 = round1_shift_reduce_extract_c(&a, &b, &c, m, K_SKIP, &r, &table);
        let out2 = round1_shift_reduce_extract_c(&a, &b, &c, m, K_SKIP, &r, &table);
        assert_eq!(out1, out2);
    }

    /// **The defining cross-check**: `C_s · (opt_AB + opt_C) == naive_AB + naive_C`,
    /// element-wise on Λ. Verifies all three optimization layers compose
    /// correctly — geometric small eq, geometric medium eq, and the D⁻¹
    /// pre-scaling.
    #[test]
    fn matches_naive_with_c_s_factor() {
        let c_s = c_s_f128();
        for &m in &[13usize, 14, 15] {
            let mut rng = Rng::new(100 + m as u64);
            let a = rng.bits(1 << m);
            let b = rng.bits(1 << m);
            let c = rng.bits(1 << m);
            let outer = rng.f128_vec(m - K_SKIP - N_INNER);
            let r = build_protocol_r(m, &outer);
            let table = make_inv_table();

            let (naive_ab, naive_c) = round1_naive(&a, &b, &c, m, K_SKIP, &r);
            let (opt_ab, opt_c) = round1_shift_reduce_extract_c(&a, &b, &c, m, K_SKIP, &r, &table);

            // Combined: C_s · (opt_AB + opt_C) == naive_AB + naive_C
            for i in 0..ELL {
                let lhs = naive_ab[i] + naive_c[i];
                let rhs = c_s * (opt_ab[i] + opt_c[i]);
                assert_eq!(
                    lhs, rhs,
                    "combined mismatch at m={m}, i={i}:\n  naive={lhs:?}\n  C_s·opt={rhs:?}"
                );
            }

            // Stronger: the AB and C pieces match independently (the AB-only
            // shift_reduce and the C bit_transpose both drop the same C_s).
            for i in 0..ELL {
                assert_eq!(naive_ab[i], c_s * opt_ab[i], "AB mismatch at i={i}");
                assert_eq!(naive_c[i], c_s * opt_c[i], "C mismatch at i={i}");
            }
        }
    }

    /// The structured-b shortcut paths (all-ones 8-K block → a-only kernel;
    /// single-live-K0 block → one dual transform) against the naive oracle.
    /// Random data never exercises them, so craft b: first quarter all-ones,
    /// second quarter zero except each block's first 64 bits, rest random.
    #[test]
    fn matches_naive_with_structured_b_shortcuts() {
        let c_s = c_s_f128();
        for &m in &[13usize, 14, 15] {
            let mut rng = Rng::new(4200 + m as u64);
            let a = rng.bits(1 << m);
            let mut b = rng.bits(1 << m);
            let n = 1usize << m;
            for (i, slot) in b.iter_mut().enumerate() {
                if i < n / 4 {
                    *slot = true; // all-ones blocks
                } else if i < n / 2 {
                    // single-K0 blocks: only the first 64 bits of each
                    // 512-bit (8-K-word) block survive.
                    if i % 512 >= 64 {
                        *slot = false;
                    }
                }
            }
            let c = rng.bits(1 << m);
            let outer = rng.f128_vec(m - K_SKIP - N_INNER);
            let r = build_protocol_r(m, &outer);
            let table = make_inv_table();

            let (naive_ab, naive_c) = round1_naive(&a, &b, &c, m, K_SKIP, &r);
            let (opt_ab, opt_c) = round1_shift_reduce_extract_c(&a, &b, &c, m, K_SKIP, &r, &table);
            for i in 0..ELL {
                assert_eq!(naive_ab[i], c_s * opt_ab[i], "AB mismatch at m={m}, i={i}");
                assert_eq!(naive_c[i], c_s * opt_c[i], "C mismatch at m={m}, i={i}");
            }
        }
    }

    #[test]
    fn small_and_medium_challenges_sanity() {
        // Reach into the constants and verify their structural identities.
        // Medium: β_i · (1 + γ^{2^{i-1}}) == γ^{2^{i-1}}.
        let med = medium_challenges_ghash();
        let powers = [1u64 << 1, 1u64 << 2, 1u64 << 4, 1u64 << 8];
        for (i, &p) in powers.iter().enumerate() {
            let g = F128 { lo: p, hi: 0 };
            assert_eq!(med[i] * (F128::ONE + g), g, "β_{i} identity");
        }

        // D · D_inv == 1.
        let d_inv_val = d_inv();
        let g1 = F128 {
            lo: 1u64 << 1,
            hi: 0,
        };
        let g2 = F128 {
            lo: 1u64 << 2,
            hi: 0,
        };
        let g4 = F128 {
            lo: 1u64 << 4,
            hi: 0,
        };
        let g8 = F128 {
            lo: 1u64 << 8,
            hi: 0,
        };
        let d = (F128::ONE + g1) * (F128::ONE + g2) * (F128::ONE + g4) * (F128::ONE + g8);
        assert_eq!(d * d_inv_val, F128::ONE);
    }

    /// Full-entry equivalence: the stripe-C round 1 must match the classic
    /// entry on all three outputs, dense and padded.
    #[test]
    fn stripe_c_entry_matches_classic() {
        use crate::lincheck::pack_z_lincheck;
        use crate::zerocheck::univariate_skip::pack_bits;

        let k_log = 14usize;
        for &(m, useful) in &[(17usize, 1usize << 14), (18, 1 << 14), (18, 3 << 12)] {
            let mut rng = Rng::new(0x57217E5 + m as u64 + useful as u64);
            let a_bits = rng.bits(1 << m);
            let b_bits = rng.bits(1 << m);
            let mut z_bits = rng.bits(1 << m);
            // Honest padding: zero the rows >= useful in every block.
            for (i, bit) in z_bits.iter_mut().enumerate() {
                if (i & ((1 << k_log) - 1)) >= useful {
                    *bit = false;
                }
            }
            let a_p = pack_bits(&a_bits);
            let b_p = pack_bits(&b_bits);
            let c_p = pack_bits(&z_bits);
            let stripe = pack_z_lincheck(&z_bits, m, k_log);
            let outer = rng.f128_vec(m - K_SKIP - N_INNER);
            let r = build_protocol_r(m, &outer);
            let table = make_inv_table();
            let padding = PaddingSpec::dense(m);

            let classic = round1_shift_reduce_extract_c_packed_padded_with_s_hat_v(
                &a_p, &b_p, &c_p, m, K_SKIP, &r, &table, &padding,
            );
            let striped = round1_shift_reduce_extract_c_packed_padded_with_s_hat_v_stripe_c(
                &a_p,
                &b_p,
                &c_p,
                m,
                K_SKIP,
                &r,
                &table,
                &padding,
                StripeC {
                    stripe: &stripe,
                    k_log,
                    useful_bits: useful,
                    banked_c: None,
                },
                None,
            );
            assert_eq!(classic.0, striped.0, "res_ab at m={m} useful={useful}");
            assert_eq!(
                classic.1, striped.1,
                "res_c_lifted at m={m} useful={useful}"
            );
            assert_eq!(classic.2, striped.2, "s_hat_v_c at m={m} useful={useful}");

            // The hoisted AB precompute must be bit-identical to inline prep.
            let ab_pre = precompute_round1_ab(&a_p, &b_p, m, K_SKIP, &table, &padding);
            let pre = round1_shift_reduce_extract_c_packed_padded_with_s_hat_v_stripe_c(
                &a_p,
                &b_p,
                &c_p,
                m,
                K_SKIP,
                &r,
                &table,
                &padding,
                StripeC {
                    stripe: &stripe,
                    k_log,
                    useful_bits: useful,
                    banked_c: None,
                },
                Some(&ab_pre),
            );
            assert_eq!(classic.0, pre.0, "ab_pre res_ab at m={m} useful={useful}");
            assert_eq!(classic.1, pre.1, "ab_pre res_c at m={m} useful={useful}");
            assert_eq!(classic.2, pre.2, "ab_pre s_hat_v at m={m} useful={useful}");
        }
    }

    /// The stripe-fold C path must reproduce the drain's banks bit-for-bit.
    /// Banks are recovered from the s_hat_v_c wire output via the module's
    /// own constants, and the lifted C message is cross-checked too.
    /// The banked stripe capture: (a) its flat banks are bit-identical to
    /// the bank-only variant's; (b) `Σ_e eq(r[7..7+c], e)·banked[e]`
    /// reconstructs the flat canonical `s_hat_v_c` exactly.
    #[test]
    fn stripe_banked_s_hat_v_c_matches_flat() {
        use crate::lincheck::pack_z_lincheck;
        use crate::zerocheck::univariate_skip::{build_eq, pack_bits};

        for &(m, c) in &[(17usize, 3usize), (18, 5), (18, 6)] {
            let k_log = 14usize;
            let mut rng = Rng::new(0xBA2CED + (m * 31 + c) as u64);
            let a_bits = rng.bits(1 << m);
            let b_bits = rng.bits(1 << m);
            let z_bits = rng.bits(1 << m);
            let a_p = pack_bits(&a_bits);
            let b_p = pack_bits(&b_bits);
            let c_p = pack_bits(&z_bits);
            let stripe = pack_z_lincheck(&z_bits, m, k_log);
            let outer = rng.f128_vec(m - K_SKIP - N_INNER);
            let r = build_protocol_r(m, &outer);
            let table = make_inv_table();
            let padding = PaddingSpec::dense(m);

            let (_ab, _c_lifted, s_hat_v_c) =
                round1_shift_reduce_extract_c_packed_padded_with_s_hat_v(
                    &a_p, &b_p, &c_p, m, K_SKIP, &r, &table, &padding,
                );
            let (b0_ref, b1_ref) = round1_c_banks_from_stripe(&stripe, m, k_log, 1 << k_log, &r);
            let (b0, b1, banked) =
                round1_c_banks_from_stripe_with_banked(&stripe, m, k_log, 1 << k_log, &r, c);
            assert_eq!(b0, b0_ref, "flat bank0 at (m={m}, c={c})");
            assert_eq!(b1, b1_ref, "flat bank1 at (m={m}, c={c})");

            let lo_eq = build_eq(&r[7..7 + c]);
            let mut recon = vec![F128::ZERO; 2 * ELL];
            for (e, bank) in banked.iter().enumerate() {
                for (b, &v) in bank.iter().enumerate() {
                    recon[b] += lo_eq[e] * v;
                }
            }
            assert_eq!(recon, s_hat_v_c, "banked reconstruction at (m={m}, c={c})");
        }
    }

    #[test]
    fn stripe_c_banks_match_drain_banks() {
        use crate::lincheck::pack_z_lincheck;
        use crate::zerocheck::univariate_skip::pack_bits;

        for &m in &[17usize, 18] {
            let k_log = 14usize;
            let mut rng = Rng::new(0x57217EC + m as u64);
            let a_bits = rng.bits(1 << m);
            let b_bits = rng.bits(1 << m);
            let z_bits = rng.bits(1 << m);
            let a_p = pack_bits(&a_bits);
            let b_p = pack_bits(&b_bits);
            let c_p = pack_bits(&z_bits);
            let stripe = pack_z_lincheck(&z_bits, m, k_log);
            let outer = rng.f128_vec(m - K_SKIP - N_INNER);
            let r = build_protocol_r(m, &outer);
            let table = make_inv_table();
            let padding = PaddingSpec::dense(m);

            let (_ab, c_lifted, s_hat_v_c) =
                round1_shift_reduce_extract_c_packed_padded_with_s_hat_v(
                    &a_p, &b_p, &c_p, m, K_SKIP, &r, &table, &padding,
                );
            let (bank0, bank1) = round1_c_banks_from_stripe(&stripe, m, k_log, 1 << k_log, &r);

            let c_2 = c_2_small_f128();
            let alpha_inv = alpha_inv_f128();
            for lane in 0..ELL {
                assert_eq!(
                    c_2 * bank0[lane],
                    s_hat_v_c[lane],
                    "bank0 lane {lane} at m={m}"
                );
                assert_eq!(
                    c_2 * alpha_inv * bank1[lane],
                    s_hat_v_c[ELL + lane],
                    "bank1 lane {lane} at m={m}"
                );
            }
            let mut comb = [F128::ZERO; ELL];
            for lane in 0..ELL {
                comb[lane] = bank0[lane] + bank1[lane];
            }
            let lifted = ntt_extend_f128_vec_ghash(&comb, &table);
            assert_eq!(lifted, c_lifted, "lifted C message at m={m}");
        }
    }

    #[test]
    fn parallel_matches_serial() {
        // At small m the parallel overhead dominates, but the *output* must
        // still match the serial version bit-for-bit. F128 XOR-sum reduction
        // is commutative + associative, so any thread-scheduling order yields
        // the same result.
        for &m in &[13usize, 14, 15] {
            let mut rng = Rng::new(0xCAFE_F00D + m as u64);
            let a = rng.bits(1 << m);
            let b = rng.bits(1 << m);
            let c = rng.bits(1 << m);
            let outer = rng.f128_vec(m - K_SKIP - N_INNER);
            let r = build_protocol_r(m, &outer);
            let table = make_inv_table();
            let a_p = pack_bits(&a);
            let b_p = pack_bits(&b);
            let c_p = pack_bits(&c);

            let (par_ab, par_c) =
                round1_shift_reduce_extract_c_packed(&a_p, &b_p, &c_p, m, K_SKIP, &r, &table);
            let (ser_ab, ser_c) = round1_shift_reduce_extract_c_packed_serial(
                &a_p, &b_p, &c_p, m, K_SKIP, &r, &table,
            );

            assert_eq!(par_ab, ser_ab, "parallel AB ≠ serial AB at m={m}");
            assert_eq!(par_c, ser_c, "parallel C ≠ serial C at m={m}");
        }
    }

    /// **Padding skip is byte-identical to the dense path.** On a witness
    /// where bits `[useful_bits, 2^k_log)` of every block are honestly zero,
    /// the padded univariate round message path must produce the same `(round1_ab, round1_c)`
    /// vectors as the dense path — every skipped chunk would have contributed
    /// a literal zero to the dense sum (the convert table maps φ_8(0) = 0).
    ///
    /// Covers the three hash padding shapes:
    ///   - BLAKE3: k_log=14, useful=15409 → b_med_counts ≈ [16, 15]
    ///   - SHA-2:  k_log=15, useful=31401 → b_med_counts ≈ [16, 16, 16, 14]
    ///   - Keccak: k_log=16, useful=42560 → b_med_counts = [16, 16, 16, 16, 16, 4, 0, 0]
    ///     (this is the only shape that exercises the full-skip case.)
    #[test]
    fn padded_matches_dense_with_zero_padding() {
        // (k_log, useful_bits, n_blocks_log) — pick n_blocks_log so
        // m = k_log + n_blocks_log is small enough to keep the test fast
        // while still exercising the kernel's parallel + boundary paths.
        let cases = [
            (14usize, 15_409usize, 0usize), // BLAKE3, m=14
            (15, 31_401, 0),                // SHA-2,  m=15
            (16, 42_560, 0),                // Keccak, m=16
            (16, 42_560, 3),                // Keccak, m=19 (multiple hashes)
        ];

        for (k_log, useful_bits, n_blocks_log) in cases {
            let m = k_log + n_blocks_log;
            assert!(m >= K_SKIP + N_INNER);

            let mut rng = Rng::new(0xBEEF_DEAD_u64.wrapping_add((k_log * 31 + m) as u64));
            let n_blocks = 1usize << n_blocks_log;
            let total_bits = 1usize << m;
            let block_size = 1usize << k_log;

            // Random witness, but force bits [useful_bits, 2^k_log) of every
            // block to zero (mirrors the hash-module witness layout).
            let mut a = rng.bits(total_bits);
            let mut b = rng.bits(total_bits);
            let mut c = rng.bits(total_bits);
            for blk in 0..n_blocks {
                for j in useful_bits..block_size {
                    let idx = blk * block_size + j;
                    a[idx] = false;
                    b[idx] = false;
                    c[idx] = false;
                }
            }

            let outer = rng.f128_vec(m - K_SKIP - N_INNER);
            let r = build_protocol_r(m, &outer);
            let table = make_inv_table();
            let a_p = pack_bits(&a);
            let b_p = pack_bits(&b);
            let c_p = pack_bits(&c);

            let (dense_ab, dense_c) =
                round1_shift_reduce_extract_c_packed(&a_p, &b_p, &c_p, m, K_SKIP, &r, &table);
            let padding = PaddingSpec::uniform(k_log, useful_bits, n_blocks);
            let (padded_ab, padded_c) = round1_shift_reduce_extract_c_packed_padded(
                &a_p, &b_p, &c_p, m, K_SKIP, &r, &table, &padding,
            );

            assert_eq!(
                dense_ab, padded_ab,
                "AB mismatch: k_log={k_log}, useful={useful_bits}, m={m}"
            );
            assert_eq!(
                dense_c, padded_c,
                "C mismatch: k_log={k_log}, useful={useful_bits}, m={m}"
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_bit_transpose_matches_scalar() {
        let mut rng = Rng::new(0xB17_BB17);
        for _ in 0..64 {
            let mut input = [0u8; 64];
            for byte in input.iter_mut() {
                *byte = (rng.next_u64() & 0xff) as u8;
            }
            let mut out_scalar = [0u8; 64];
            let mut out_neon = [0u8; 64];
            bit_transpose_64bytes_scalar(&input, &mut out_scalar);
            // SAFETY: on aarch64.
            unsafe { bit_transpose_64bytes_neon(&input, &mut out_neon) };
            assert_eq!(out_scalar, out_neon, "bit_transpose disagreement");
        }
    }

    #[cfg(target_arch = "aarch64")]
    /// The structurally-zero-b fast path in `fused_apply_one_k` must be exact.
    /// Random witnesses essentially never contain an all-zero 8-byte b K-row,
    /// so the general oracle above does not reach it; craft the cases directly.
    /// Also covers all-ones and mixed rows so the guard cannot pass wrongly.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_fused_inner_matches_scalar_on_pinned_b_rows() {
        let mut rng = Rng::new(0x5EED_0B);
        let m = 14;
        let table = make_inv_table();
        let a_packed = super::super::univariate_skip::pack_bits(&rng.bits(1 << m));

        // Patterns applied to every 8-byte K-row of the b window under test.
        let patterns: [(&str, fn(usize) -> u8); 4] = [
            ("all-zero", |_| 0x00),
            ("all-ones", |_| 0xff),
            ("zero-then-ones", |i| if i < 32 { 0x00 } else { 0xff }),
            ("one-nonzero-byte", |i| if i == 3 { 0x01 } else { 0x00 }),
        ];

        let mut a_col = vec![F8::ZERO; ELL];
        let mut b_col = vec![F8::ZERO; ELL];
        for (name, f) in patterns {
            let mut b_packed = vec![0u8; a_packed.len()];
            for (i, byte) in b_packed.iter_mut().enumerate() {
                *byte = f(i % 64);
            }
            for &(chunk_byte_base, b_med) in &[(0usize, 0usize), (64, 5), (1024, 7)] {
                let needed = chunk_byte_base + b_med * N_CHUNKS * 8 + 8 * N_CHUNKS;
                if needed > a_packed.len() {
                    continue;
                }
                let mut out_scalar = [0u8; 64];
                let mut out_fused = [0u8; 64];
                shift_reduce_inner_ab_scalar(
                    &a_packed,
                    &b_packed,
                    &table,
                    chunk_byte_base,
                    b_med,
                    &mut out_scalar,
                    &mut a_col,
                    &mut b_col,
                );
                shift_reduce_inner_ab_fused_neon(
                    &a_packed,
                    &b_packed,
                    &table,
                    chunk_byte_base,
                    b_med,
                    &mut out_fused,
                );
                assert_eq!(
                    out_fused, out_scalar,
                    "pattern={name} base={chunk_byte_base} b_med={b_med}"
                );
            }
        }
    }

    // NEON-only: `shift_reduce_inner_ab_fused_neon` does not exist off aarch64,
    // so without this gate the x86 CI leg fails to COMPILE the test crate.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_fused_inner_matches_scalar_inner() {
        // The new register-fused NEON kernel — verify against the same scalar
        // oracle as the intermediate one.
        let mut rng = Rng::new(0xF050D);
        let m = 14;
        let table = make_inv_table();
        let a_bits = rng.bits(1 << m);
        let b_bits = rng.bits(1 << m);
        let a_packed = pack_bits(&a_bits);
        let b_packed = pack_bits(&b_bits);

        let mut a_col = vec![F8::ZERO; ELL];
        let mut b_col = vec![F8::ZERO; ELL];

        for &(chunk_byte_base, b_med) in &[(0usize, 0usize), (64, 5), (1024, 7), (4096, 15)] {
            let needed = chunk_byte_base + b_med * N_CHUNKS * 8 + 8 * N_CHUNKS;
            if needed > a_packed.len() {
                continue;
            }
            let mut out_scalar = [0u8; 64];
            let mut out_fused = [0u8; 64];
            shift_reduce_inner_ab_scalar(
                &a_packed,
                &b_packed,
                &table,
                chunk_byte_base,
                b_med,
                &mut out_scalar,
                &mut a_col,
                &mut b_col,
            );
            shift_reduce_inner_ab_fused_neon(
                &a_packed,
                &b_packed,
                &table,
                chunk_byte_base,
                b_med,
                &mut out_fused,
            );
            assert_eq!(
                out_scalar, out_fused,
                "fused-neon disagrees with scalar at (base={chunk_byte_base}, b_med={b_med})"
            );
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "gfni"))]
    #[test]
    fn x86_gfni_sse_inner_matches_scalar_inner() {
        // The SSE/GFNI fallback must remain byte-identical to the scalar oracle.
        let mut rng = Rng::new(0xF050D);
        let m = 14;
        let table = make_inv_table();
        let a_bits = rng.bits(1 << m);
        let b_bits = rng.bits(1 << m);
        let a_packed = pack_bits(&a_bits);
        let b_packed = pack_bits(&b_bits);

        let mut a_col = vec![F8::ZERO; ELL];
        let mut b_col = vec![F8::ZERO; ELL];

        for &(chunk_byte_base, b_med) in &[(0usize, 0usize), (64, 5), (1024, 7), (4096, 15)] {
            let needed = chunk_byte_base + b_med * N_CHUNKS * 8 + 8 * N_CHUNKS;
            if needed > a_packed.len() {
                continue;
            }
            let mut out_scalar = [0u8; 64];
            let mut out_x86 = [0u8; 64];
            shift_reduce_inner_ab_scalar(
                &a_packed,
                &b_packed,
                &table,
                chunk_byte_base,
                b_med,
                &mut out_scalar,
                &mut a_col,
                &mut b_col,
            );
            // SAFETY: gated on gfni target feature.
            unsafe {
                shift_reduce_inner_ab_x86_sse(
                    &a_packed,
                    &b_packed,
                    &table,
                    chunk_byte_base,
                    b_med,
                    &mut out_x86,
                    &mut a_col,
                    &mut b_col,
                );
            }
            assert_eq!(
                out_scalar, out_x86,
                "gfni disagrees with scalar at (base={chunk_byte_base}, b_med={b_med})"
            );
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "gfni",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ))]
    #[test]
    fn x86_gfni_avx512_inner_matches_scalar_inner() {
        let mut rng = Rng::new(0xA5_512);
        let m = 14;
        let table = make_inv_table();
        let a_bits = rng.bits(1 << m);
        let b_bits = rng.bits(1 << m);
        let a_packed = pack_bits(&a_bits);
        let b_packed = pack_bits(&b_bits);
        let mut a_col = vec![F8::ZERO; ELL];
        let mut b_col = vec![F8::ZERO; ELL];

        for &(chunk_byte_base, b_med) in &[(0usize, 0usize), (64, 5), (1024, 7), (4096, 15)] {
            let needed = chunk_byte_base + b_med * N_CHUNKS * 8 + 8 * N_CHUNKS;
            if needed > a_packed.len() {
                continue;
            }
            let mut out_scalar = [0u8; 64];
            let mut out_avx512 = [0u8; 64];
            shift_reduce_inner_ab_scalar(
                &a_packed,
                &b_packed,
                &table,
                chunk_byte_base,
                b_med,
                &mut out_scalar,
                &mut a_col,
                &mut b_col,
            );
            // SAFETY: test is compiled only when all kernel features are active.
            unsafe {
                shift_reduce_inner_ab_x86_avx512(
                    &a_packed,
                    &b_packed,
                    &table,
                    chunk_byte_base,
                    b_med,
                    &mut out_avx512,
                );
            }
            assert_eq!(
                out_scalar, out_avx512,
                "avx512/gfni disagrees with scalar at (base={chunk_byte_base}, b_med={b_med})"
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_inner_matches_scalar_inner() {
        // Pin down the NEON kernel directly: same inputs, same output bytes.
        let mut rng = Rng::new(0x5EED);
        let m = 14;
        let table = make_inv_table();
        let n_chunks = 1 << (K_SKIP / 8); // unused; just sanity
        let _ = n_chunks;
        let a_bits = rng.bits(1 << m);
        let b_bits = rng.bits(1 << m);
        let a_packed = pack_bits(&a_bits);
        let b_packed = pack_bits(&b_bits);

        let mut a_col = vec![F8::ZERO; ELL];
        let mut b_col = vec![F8::ZERO; ELL];

        // A few representative (chunk_byte_base, b_med) values.
        for &(chunk_byte_base, b_med) in &[(0usize, 0usize), (64, 5), (1024, 7), (4096, 15)] {
            // Guard: don't read past the witness.
            let needed = chunk_byte_base + b_med * N_CHUNKS * 8 + 8 * N_CHUNKS;
            if needed > a_packed.len() {
                continue;
            }
            let mut out_scalar = [0u8; 64];
            let mut out_neon = [0u8; 64];
            shift_reduce_inner_ab_scalar(
                &a_packed,
                &b_packed,
                &table,
                chunk_byte_base,
                b_med,
                &mut out_scalar,
                &mut a_col,
                &mut b_col,
            );
            shift_reduce_inner_ab_neon(
                &a_packed,
                &b_packed,
                &table,
                chunk_byte_base,
                b_med,
                &mut out_neon,
                &mut a_col,
                &mut b_col,
            );
            assert_eq!(
                out_scalar, out_neon,
                "scalar/neon inner disagree at (base={chunk_byte_base}, b_med={b_med})"
            );
        }
    }

    #[test]
    fn convert_table_structure() {
        // convert[b][v] == γ^b · φ_8(v); check at a handful of (b, v).
        let t = convert_table();
        let mut g_pow = F128::ONE;
        for b in 0..16 {
            for &v in &[0u8, 1, 0x57, 0xFF] {
                let expected = g_pow * PHI_8_TABLE[v as usize];
                assert_eq!(t[b * 256 + v as usize], expected, "b={b}, v={v}");
            }
            g_pow = mul_by_x(g_pow);
        }
    }

    /// The two-bank fusion variant produces `(res_ab, res_c_lifted)` that
    /// matches the existing optimized output, AND a `s_hat_v_c` that matches
    /// the scalar-oracle's canonical form.
    #[test]
    fn fusion_matches_existing_and_scalar_oracle() {
        for &m in &[13usize, 14, 15] {
            let mut rng = Rng::new(0xF00D_u64.wrapping_add(m as u64));
            let a = pack_bits(&rng.bits(1 << m));
            let b = pack_bits(&rng.bits(1 << m));
            let c = pack_bits(&rng.bits(1 << m));
            let mut r = vec![F128::ZERO; m];
            // Friendly inner constants must match the optimization's
            // expectations: 3 small + 4 medium ghash.
            for i in 0..3 {
                r[K_SKIP + i] = phi8(F8(SMALL_CHAL_F8[i]));
            }
            let medium = medium_challenges_ghash();
            for i in 0..4 {
                r[K_SKIP + 3 + i] = medium[i];
            }
            for i in 0..K_SKIP {
                r[i] = rng.f128();
            }
            for i in (K_SKIP + N_INNER)..m {
                r[i] = rng.f128();
            }

            let inv_table = {
                let ntt_s = AdditiveNttGf8::new(K_SKIP, F8::ZERO);
                let ntt_l = AdditiveNttGf8::new(K_SKIP, F8(1u8 << K_SKIP));
                InvNttTableByteSingleGf8::new(&ntt_s, &ntt_l)
            };

            // Reference 1: existing optimized output (no s_hat_v).
            let (ref_ab, ref_c) = round1_shift_reduce_extract_c_packed_padded(
                &a,
                &b,
                &c,
                m,
                K_SKIP,
                &r,
                &inv_table,
                &PaddingSpec::dense(m),
            );

            // Reference 2: scalar oracle (canonical s_hat_v_c).
            let (_, _, oracle_s_hat_v) =
                round1_extract_c_packed_with_s_hat_v(&a, &b, &c, m, K_SKIP, &r, &inv_table);

            // System under test.
            let (got_ab, got_c, got_s_hat_v) =
                round1_shift_reduce_extract_c_packed_padded_with_s_hat_v(
                    &a,
                    &b,
                    &c,
                    m,
                    K_SKIP,
                    &r,
                    &inv_table,
                    &PaddingSpec::dense(m),
                );

            assert_eq!(got_ab, ref_ab, "res_ab mismatch at m={m}");
            assert_eq!(got_c, ref_c, "res_c_lifted mismatch at m={m}");
            assert_eq!(got_s_hat_v.len(), 2 * ELL, "s_hat_v length at m={m}");
            assert_eq!(
                got_s_hat_v, oracle_s_hat_v,
                "s_hat_v_c mismatch vs scalar oracle at m={m}"
            );
        }
    }

    #[test]
    fn streaming_round1_matches_packed_multi_slot_bit_identical() {
        use super::round1_shift_reduce_extract_c_streaming_with_s_hat_v;
        use crate::r1cs::SparseBinaryMatrix;
        use crate::schedule::{Registry, TableClass, TableType};
        use crate::union::{BooleanDenseSlot, UnionInstance};
        use crate::zerocheck::AbTileStream;

        let nu = 8usize;
        let s0 = SparseBinaryMatrix::new(1 << 9, 1 << 9, vec![Vec::new(); 1 << 9]);
        let s1 = SparseBinaryMatrix::new(1 << 8, 1 << 8, vec![Vec::new(); 1 << 8]);
        let reg = Registry::new(
            vec![
                TableType {
                    k_log: 9,
                    useful_bits: 211,
                    a_0: s0.clone(),
                    b_0: s0.clone(),
                    c_0: s0,
                    const_pin: None,
                    class: TableClass::Boolean,
                    io_schema: Vec::new(),
                },
                TableType {
                    k_log: 8,
                    useful_bits: 130,
                    a_0: s1.clone(),
                    b_0: s1.clone(),
                    c_0: s1,
                    const_pin: None,
                    class: TableClass::Boolean,
                    io_schema: Vec::new(),
                },
            ],
            nu,
        );
        let union = UnionInstance::new(&reg, vec![197, 256]); // partial + full
        let m = union.m_bool();
        let padding = union.boolean_padding_spec();
        let dense_slots = union.boolean_dense_slots();

        let mut rng = Rng::new(0xA2_01);
        let n_words = 1usize << (m - 7);
        let mut a_words = vec![F128::ZERO; n_words];
        let mut b_words = vec![F128::ZERO; n_words];
        let mut c_words = vec![F128::ZERO; n_words];
        let mut q = vec![F128::ZERO; union.committed_words()];
        for s in &dense_slots {
            for col in 0..s.used_cols {
                for row in 0..s.n_t {
                    let w_idx = s.padded_word_start + (col << nu) + row;
                    let a_val = F128::new(rng.next_u64(), rng.next_u64());
                    let b_val = F128::new(rng.next_u64(), rng.next_u64());
                    let c_val = F128::new(rng.next_u64(), rng.next_u64());
                    a_words[w_idx] = a_val;
                    b_words[w_idx] = b_val;
                    c_words[w_idx] = c_val;
                    q[s.dense_word_start + col * s.n_t + row] = c_val;
                }
            }
        }
        let as_bytes = |v: &[F128]| -> &[u8] {
            unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 16) }
        };
        let a_packed = as_bytes(&a_words);
        let b_packed = as_bytes(&b_words);
        let c_packed = as_bytes(&c_words);

        struct SliceStream<'a> {
            a: &'a [F128],
            b: &'a [F128],
            slots: &'a [BooleanDenseSlot],
            nu: usize,
        }
        impl AbTileStream for SliceStream<'_> {
            fn stream_ab_tiles<S, Init, OnTile, Merge>(
                &self,
                init_state: Init,
                on_tile: OnTile,
                _merge: Merge,
            ) -> S
            where
                S: Send,
                Init: Fn() -> S + Sync + Send,
                OnTile: Fn(&mut S, usize, usize, usize, &[u8], &[u8]) + Sync + Send,
                Merge: Fn(S, S) -> S + Sync + Send,
            {
                let mut st = init_state();
                let mut a_tile = [F128::ZERO; 256];
                let mut b_tile = [F128::ZERO; 256];
                for s in self.slots {
                    for col in 0..s.used_cols {
                        for row_start in (0..s.n_t).step_by(256) {
                            let live = (s.n_t - row_start).min(256);
                            let tile_words = live.next_multiple_of(64);
                            let word_start = s.padded_word_start + (col << self.nu) + row_start;
                            a_tile[..live].copy_from_slice(&self.a[word_start..word_start + live]);
                            a_tile[live..tile_words].fill(F128::ZERO);
                            b_tile[..live].copy_from_slice(&self.b[word_start..word_start + live]);
                            b_tile[live..tile_words].fill(F128::ZERO);
                            let ab = unsafe {
                                core::slice::from_raw_parts(a_tile.as_ptr().cast::<u8>(), tile_words * 16)
                            };
                            let bb = unsafe {
                                core::slice::from_raw_parts(b_tile.as_ptr().cast::<u8>(), tile_words * 16)
                            };
                            on_tile(&mut st, word_start, live, tile_words, ab, bb);
                        }
                    }
                }
                st
            }
        }

        let outer = rng.f128_vec(m - K_SKIP - N_INNER);
        let r = build_protocol_r(m, &outer);
        let inv_table = make_inv_table();

        let (ref_ab, ref_c, ref_sv) = round1_shift_reduce_extract_c_packed_padded_with_s_hat_v(
            a_packed, b_packed, c_packed, m, K_SKIP, &r, &inv_table, &padding,
        );
        let stream = SliceStream {
            a: &a_words,
            b: &b_words,
            slots: &dense_slots,
            nu,
        };
        let (got_ab, got_c, got_sv) = round1_shift_reduce_extract_c_streaming_with_s_hat_v(
            &stream,
            &q,
            &dense_slots,
            nu,
            m,
            K_SKIP,
            &r,
            &inv_table,
            &padding,
        );
        assert_eq!(got_ab, ref_ab, "streaming R1 res_ab mismatch");
        assert_eq!(got_c, ref_c, "streaming R1 res_c_lifted mismatch");
        assert_eq!(got_sv, ref_sv, "streaming R1 s_hat_v_c mismatch");
    }
}
