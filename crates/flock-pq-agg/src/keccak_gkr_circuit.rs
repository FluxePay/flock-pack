//! General in-circuit `dovetail-keccak-gkr` + `BinaryBatch` verifier over `GF(2^128)`.
//!
//! Uses [`TableKind::F128TowerMul`] (general FMA `a * b + c` in `GF(2^128)`) and
//! [`TableKind::Word64Xor`] (for `linear_transpose` and characteristic-2 additions).
//! Parameterized over any [`GkrChainParams`] (`hash_blocks`, `sampler_blocks`, `seed_lanes`)
//! and any in-circuit [`F128TranscriptCircuit`] transcript backend (Keccak Spongefish / custom).

use flock_field::F128;

use crate::circuit::{TraceBuilder, WireId};
use crate::lift_circuit::eq_table_f128_circuit;
use crate::sponge_circuit::KeccakSpongeCircuit;

/// Keccak-f[1600] geometry constants (matching `dovetail-keccak-gkr`).
pub const KECCAK_BITS: usize = 1600;
pub const KECCAK_LANES: usize = 25;
pub const KECCAK_ROUNDS: usize = 24;
pub const KECCAK_LAYERS: usize = 12;
pub const KECCAK_LOCAL_VARS: usize = 11;
pub const KECCAK_LANE_VARS: usize = 5;
pub const KECCAK_RATE_LANES: usize = 17;
pub const KECCAK_PACK: usize = 16;
pub const KECCAK_INSTANCE_VARS: usize = 4;
pub const KECCAK_EMBED_BITS: usize = 24;
pub const KECCAK_PRODUCT_BITS: usize = 2 * KECCAK_EMBED_BITS - 1; // 47

/// Keccak-f[1600] iota round constants.
pub const KECCAK_RC: [u64; KECCAK_ROUNDS] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Keccak-f[1600] rho left-rotation offsets for lanes `x + 5*y`.
pub const KECCAK_RHO: [usize; KECCAK_LANES] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

/// Keccak-f[1600] pi lane permutation: `x + 5*y -> y + 5*((2x + 3y) mod 5)`.
pub const KECCAK_PI: [usize; KECCAK_LANES] = {
    let mut p = [0usize; KECCAK_LANES];
    let mut i = 0;
    while i < KECCAK_LANES {
        let (x, y) = (i % 5, i / 5);
        p[i] = y + 5 * ((2 * x + 3 * y) % 5);
        i += 1;
    }
    p
};

/// RMFE embedding & projection constants (exact match to `dovetail-keccak-gkr/src/verify.rs`).
pub const RMFE_EMBED: [u32; KECCAK_PACK] = [
    0x40_c50b, 0x7f_79f2, 0x4b_4e0a, 0x72_740c, 0x53_57da, 0x1d_1c9e, 0x04_be6e, 0x78_5246,
    0x09_7cdc, 0x10_9e7e, 0x1f_1454, 0x21_3cfc, 0x4c_fcc8, 0x77_5770, 0x18_7386, 0x81_8a16,
];

pub const RMFE_PROJECT: [u64; KECCAK_PACK] = [
    0x1,
    0x7fff_ffff_ffff,
    0x274e_9d3a_74e9,
    0x1d3a_74e9_d3a7,
    0x65cb_972e_5cb9,
    0x5cb9_72e5_cb97,
    0x6690_aec7_cd21,
    0x5d8f_9a42_bb1f,
    0x7348_5763_e690,
    0x3750_967c_6ea1,
    0x12cf_8dd4_259f,
    0x1ba8_4b3e_3750,
    0x0ad0_c9f7_15a1,
    0x064f_b8ad_0c9f,
    0x4568_64fb_8ad0,
    0x4000_0000_0000,
];

/// Position `k` columns along from `j` in the same row and slice.
#[inline(always)]
pub const fn keccak_along(j: usize, k: usize) -> usize {
    let (lane, z) = (j / 64, j % 64);
    64 * ((lane % 5 + k) % 5 + 5 * (lane / 5)) + z
}

/// Draw classes matching `dovetail-keccak-gkr::Draw`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GkrDraw {
    Plain,
    ProductPoint,
    LayerRound,
    LayerBatch,
    SlotRound,
    LaneStart,
}

/// In-circuit transcript interface for `GF(2^128)` GKR & BinaryBatch verification.
pub(crate) trait F128TranscriptCircuit {
    /// Observe a length-framed domain label (public constant).
    fn observe_label(&mut self, tb: &mut TraceBuilder<'_>, label: &[u8]);
    /// Observe a public `F128` constant.
    fn observe_const(&mut self, tb: &mut TraceBuilder<'_>, val: F128);
    /// Receive `n` prover `F128` scalars from the proof stream and absorb them into the transcript.
    fn next_scalars(&mut self, tb: &mut TraceBuilder<'_>, n: usize) -> Vec<WireId>;
    /// Sample a `GF(2^128)` challenge from the transcript (running any PoW work step for `draw`).
    fn sample_at(&mut self, tb: &mut TraceBuilder<'_>, draw: GkrDraw) -> WireId;
}

/// In-circuit `AkitaGf128Challenger` adapter backed directly by [`KeccakSpongeCircuit`],
/// matching `fluxe_batch_statement::keccak_batch::AkitaGf128Challenger` bit-for-bit
/// (length-framed labels, canonical 16-byte LE `GF(2^128)` observations, 16-byte challenge draws,
/// `PoW = 0` bits per `PROTOCOL_CONTRACT_V2.md` §4.5).
pub(crate) struct AkitaSpongeGf128Circuit<'a, 'b> {
    pub ks: &'a mut KeccakSpongeCircuit,
    pub messages: &'b [F128],
    pub cursor: usize,
}

impl<'a, 'b> AkitaSpongeGf128Circuit<'a, 'b> {
    pub(crate) fn new(ks: &'a mut KeccakSpongeCircuit, messages: &'b [F128]) -> Self {
        Self {
            ks,
            messages,
            cursor: 0,
        }
    }

    pub(crate) fn sample_gf128(&mut self, tb: &mut TraceBuilder<'_>) -> WireId {
        self.ks.squeeze_f128_wire(tb)
    }

    pub(crate) fn sample_gf128_vec(&mut self, tb: &mut TraceBuilder<'_>, len: usize) -> Vec<WireId> {
        (0..len).map(|_| self.sample_gf128(tb)).collect()
    }

    pub(crate) fn observe_wire(&mut self, tb: &mut TraceBuilder<'_>, w: WireId) {
        self.ks.absorb_f128_wire(tb, w);
    }

    pub(crate) fn next_witness_scalar(&mut self, tb: &mut TraceBuilder<'_>) -> WireId {
        let val = self.messages[self.cursor];
        self.cursor += 1;
        let w = tb.new_wire(val);
        self.ks.absorb_f128_wire(tb, w);
        w
    }
}

impl F128TranscriptCircuit for AkitaSpongeGf128Circuit<'_, '_> {
    fn observe_label(&mut self, tb: &mut TraceBuilder<'_>, label: &[u8]) {
        let len_bytes = (label.len() as u64).to_le_bytes();
        self.ks.absorb_public_bytes(tb, &len_bytes);
        self.ks.absorb_public_bytes(tb, label);
    }

    fn observe_const(&mut self, tb: &mut TraceBuilder<'_>, val: F128) {
        let bytes = [
            val.lo.to_le_bytes(),
            val.hi.to_le_bytes(),
        ];
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&bytes[0]);
        buf[8..16].copy_from_slice(&bytes[1]);
        self.ks.absorb_public_bytes(tb, &buf);
    }

    fn next_scalars(&mut self, tb: &mut TraceBuilder<'_>, n: usize) -> Vec<WireId> {
        (0..n).map(|_| self.next_witness_scalar(tb)).collect()
    }

    fn sample_at(&mut self, tb: &mut TraceBuilder<'_>, _draw: GkrDraw) -> WireId {
        self.sample_gf128(tb)
    }
}

/// Chain parameters matching `dovetail-keccak-gkr::chain::ChainParams`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GkrChainParams {
    pub hash_blocks: usize,
    pub sampler_blocks: usize,
    pub seed_lanes: usize,
}

impl GkrChainParams {
    /// Locked Fluxe Wave-2 client Fiat-Shamir chain (`PROTOCOL_CONTRACT_V2.md` §4.5):
    /// 4 challenge absorbs, 0 sampler blocks, 32-byte seed (`pieces = 8, PIECE_VARS = 3, cuts = 7`).
    pub const FLUXE_V2: Self = Self::new(4, 0, 4);
    #[allow(dead_code)]
    pub const ML_DSA_44: Self = Self::new(7, 1, 4);

    pub const fn new(hash_blocks: usize, sampler_blocks: usize, seed_lanes: usize) -> Self {
        assert!(hash_blocks > 0);
        assert!(sampler_blocks <= 2);
        assert!(seed_lanes > 0 && seed_lanes < KECCAK_RATE_LANES);
        Self {
            hash_blocks,
            sampler_blocks,
            seed_lanes,
        }
    }

    pub const fn permutations(self) -> usize {
        self.hash_blocks + self.sampler_blocks
    }
    pub const fn hash_pieces(self) -> usize {
        2 * self.hash_blocks
    }
    pub const fn sampler_input_piece(self) -> usize {
        self.hash_pieces()
    }
    pub const fn sampler_output_piece(self) -> usize {
        self.pieces() - 1
    }
    pub const fn pieces(self) -> usize {
        2 * self.permutations()
    }
    pub const fn piece_vars(self) -> usize {
        (self.pieces() - 1).bit_width() as usize
    }
    pub const fn piece_slots(self) -> usize {
        1usize << self.piece_vars()
    }
    pub const fn cuts(self) -> usize {
        self.hash_pieces() - 1
    }
    pub const fn boundaries(self) -> usize {
        self.hash_blocks - 1
    }
    pub const fn free_lanes(self) -> usize {
        if self.sampler_blocks == 0 {
            KECCAK_LANES - self.seed_lanes
        } else {
            (KECCAK_LANES - self.seed_lanes) + (KECCAK_LANES - KECCAK_RATE_LANES)
        }
    }
    pub const fn committed_top_lanes(self, piece_idx: usize) -> usize {
        if piece_idx < self.cuts() {
            KECCAK_LANES
        } else if piece_idx + 1 == self.hash_pieces() {
            self.seed_lanes
        } else if self.sampler_blocks > 0
            && piece_idx >= self.sampler_input_piece()
            && piece_idx < self.sampler_output_piece()
        {
            KECCAK_LANES
        } else if self.sampler_blocks > 0 && piece_idx == self.sampler_output_piece() {
            KECCAK_RATE_LANES
        } else {
            0
        }
    }
    pub const fn scheduled_round(self, piece_idx: usize, step: usize) -> Option<(usize, usize)> {
        if piece_idx >= self.pieces() || step >= KECCAK_LAYERS {
            return None;
        }
        let global = KECCAK_LAYERS * piece_idx + KECCAK_LAYERS - 1 - step;
        Some((global / KECCAK_ROUNDS, global % KECCAK_ROUNDS))
    }
}

/// Identifies a state table referenced by a GKR output claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GkrTable {
    Block(usize),
    Cut(usize),
    SamplerInput,
    SamplerCut(usize),
}

/// Claim on committed top lanes.
#[derive(Clone, Debug)]
pub struct TopClaimCircuit {
    pub instance: Vec<WireId>,
    pub piece: Vec<WireId>,
    pub lane: Vec<WireId>,
    pub value: WireId,
}

/// Linear claim on whole 1,600-bit states at one record point.
#[derive(Clone, Debug)]
pub struct StateClaimCircuit {
    pub record: Vec<WireId>,
    pub weights: Vec<WireId>,
    pub parts: Vec<(GkrTable, WireId)>,
    pub value: WireId,
}

/// Obligations returned by in-circuit `verify_keccak_gkr_chain_circuit`.
#[derive(Clone, Debug)]
pub struct ChainClaimsCircuit {
    pub tops: TopClaimCircuit,
    pub boundaries: Vec<StateClaimCircuit>,
    pub bottoms: StateClaimCircuit,
}

#[derive(Clone)]
struct LayerClaimCircuit {
    value: WireId,
    mu: Vec<WireId>,
    point: Vec<WireId>,
    weights: Vec<WireId>,
}

struct PendingClaimCircuit {
    value: WireId,
    mu: Vec<WireId>,
    pack: Vec<WireId>,
    weights: Vec<WireId>,
    parts: Vec<(GkrTable, WireId)>,
}

/// Characteristic-2 sum of `F128` wires.
pub(crate) fn sum_f128_circuit(tb: &mut TraceBuilder<'_>, wires: &[WireId]) -> WireId {
    let mut acc = tb.pub_const(F128::ZERO);
    for &w in wires {
        acc = tb.emit_f128_add(acc, w);
    }
    acc
}

/// Horner evaluation `sum_i coeffs[i] * x^i` in `GF(2^128)` via `F128TowerMul` FMAs.
pub(crate) fn poly_eval_f128_circuit(
    tb: &mut TraceBuilder<'_>,
    coeffs: &[WireId],
    x: WireId,
) -> WireId {
    let Some((&last, rest)) = coeffs.split_last() else {
        return tb.pub_const(F128::ZERO);
    };
    let mut acc = last;
    for &c in rest.iter().rev() {
        acc = tb.emit_f128_fma(acc, x, c);
    }
    acc
}

/// Inner product `sum_i a[i] * b[i]` in `GF(2^128)` via `F128TowerMul` FMAs.
pub(crate) fn dot_f128_circuit(
    tb: &mut TraceBuilder<'_>,
    a: &[WireId],
    b: &[WireId],
) -> WireId {
    assert_eq!(a.len(), b.len());
    let mut acc = tb.pub_const(F128::ZERO);
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        acc = tb.emit_f128_fma(ai, bi, acc);
    }
    acc
}

/// Multilinear evaluation of `table` (len `2^r.len()`) at `r` via direct folding in `GF(2^128)`.
pub(crate) fn multilinear_eval_f128_circuit(
    tb: &mut TraceBuilder<'_>,
    table: &[WireId],
    r: &[WireId],
) -> WireId {
    assert_eq!(table.len(), 1usize << r.len());
    let mut cur = table.to_vec();
    for &ri in r {
        let half = cur.len() / 2;
        let mut next = Vec::with_capacity(half);
        for j in 0..half {
            let lo = cur[2 * j];
            let hi = cur[2 * j + 1];
            let diff = tb.emit_f128_add(lo, hi);
            next.push(tb.emit_f128_fma(ri, diff, lo));
        }
        cur = next;
    }
    cur[0]
}

/// Equality polynomial evaluation `eq(a, b) = prod_i (1 + a_i + b_i)` in `GF(2^128)`.
pub(crate) fn eq_eval_f128_circuit(
    tb: &mut TraceBuilder<'_>,
    a: &[WireId],
    b: &[WireId],
) -> WireId {
    assert_eq!(a.len(), b.len());
    let one = tb.pub_const(F128::ONE);
    let mut prod = one;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xy = tb.emit_f128_add(x, y);
        let factor = tb.emit_f128_add(one, xy);
        prod = tb.emit_f128_mul(prod, factor);
    }
    prod
}

/// Exact adjoint `linear_transpose` of Keccak's `pi(rho(theta(.)))` on `1,600` `F128` weight wires.
/// Zero multiplications: `3,200` `Word64Xor` rows only!
pub(crate) fn linear_transpose_f128_circuit(
    tb: &mut TraceBuilder<'_>,
    w: &[WireId],
) -> Vec<WireId> {
    assert_eq!(w.len(), KECCAK_BITS);
    let zero = tb.pub_const(F128::ZERO);
    let mut g = vec![zero; KECCAK_BITS];
    for lane in 0..KECCAK_LANES {
        let rot = KECCAK_RHO[lane];
        for z in 0..64 {
            g[64 * lane + z] = w[64 * KECCAK_PI[lane] + (z + rot) % 64];
        }
    }
    let mut columns = vec![zero; 320];
    for x in 0..5 {
        for z in 0..64 {
            let mut acc = g[64 * x + z];
            for y in 1..5 {
                acc = tb.emit_f128_add(acc, g[64 * (x + 5 * y) + z]);
            }
            columns[64 * x + z] = acc;
        }
    }
    let mut d = vec![zero; 320];
    for x in 0..5 {
        let xp1 = (x + 1) % 5;
        let xp4 = (x + 4) % 5;
        for z in 0..64 {
            d[64 * x + z] =
                tb.emit_f128_add(columns[64 * xp1 + z], columns[64 * xp4 + (z + 1) % 64]);
        }
    }
    let mut out = Vec::with_capacity(KECCAK_BITS);
    for lane in 0..KECCAK_LANES {
        let x = lane % 5;
        for z in 0..64 {
            out.push(tb.emit_f128_add(g[64 * lane + z], d[64 * x + z]));
        }
    }
    out
}

/// Instance weights `mu[0..16]` at product point `s` (`RMFE_EMBED` evaluated at `s`).
fn instance_weights_circuit(tb: &mut TraceBuilder<'_>, s: WireId) -> Vec<WireId> {
    let one = tb.pub_const(F128::ONE);
    let mut powers = Vec::with_capacity(KECCAK_EMBED_BITS);
    powers.push(one);
    for b in 1..KECCAK_EMBED_BITS {
        powers.push(tb.emit_f128_mul(powers[b - 1], s));
    }
    RMFE_EMBED
        .iter()
        .map(|&e| {
            let mut acc = tb.pub_const(F128::ZERO);
            for b in 0..KECCAK_EMBED_BITS {
                if (e >> b) & 1 == 1 {
                    acc = tb.emit_f128_add(acc, powers[b]);
                }
            }
            acc
        })
        .collect()
}

/// Plain (unfactored) sumcheck round polynomial in char-2:
/// prover sends `c_0, c_2, ..., c_{n-1}`; verifier recovers `c_1 = claim + sum(c_2..)`.
fn read_plain_round_poly_circuit<T: F128TranscriptCircuit>(
    tb: &mut TraceBuilder<'_>,
    tr: &mut T,
    n: usize,
    claim: WireId,
) -> Vec<WireId> {
    let sent = tr.next_scalars(tb, n - 1);
    let c0 = sent[0];
    let tail = &sent[1..];
    let tail_sum = sum_f128_circuit(tb, tail);
    let c1 = tb.emit_f128_add(claim, tail_sum);
    let mut poly = Vec::with_capacity(n);
    poly.push(c0);
    poly.push(c1);
    poly.extend_from_slice(tail);
    poly
}

/// Equality-factored sumcheck round polynomial in char-2:
/// prover sends `c_1, ..., c_{n-1}`; verifier recovers `c_0 = claim + r * sum(c_1..)`.
fn read_eq_round_poly_circuit<T: F128TranscriptCircuit>(
    tb: &mut TraceBuilder<'_>,
    tr: &mut T,
    n: usize,
    claim: WireId,
    r: WireId,
) -> Vec<WireId> {
    let tail = tr.next_scalars(tb, n - 1);
    let tail_sum = sum_f128_circuit(tb, &tail);
    let c0 = tb.emit_f128_fma(r, tail_sum, claim);
    let mut poly = Vec::with_capacity(n);
    poly.push(c0);
    poly.extend_from_slice(&tail);
    poly
}

/// Plain sumcheck over `num_rounds` variables with `count` coefficients per round.
fn plain_sumcheck_circuit<T: F128TranscriptCircuit>(
    tb: &mut TraceBuilder<'_>,
    tr: &mut T,
    mut value: WireId,
    count: usize,
    num_rounds: usize,
    draw: GkrDraw,
) -> (Vec<WireId>, WireId) {
    let mut pt = Vec::with_capacity(num_rounds);
    for _ in 0..num_rounds {
        let poly = read_plain_round_poly_circuit(tb, tr, count, value);
        let x = tr.sample_at(tb, draw);
        pt.push(x);
        value = poly_eval_f128_circuit(tb, &poly, x);
    }
    (pt, value)
}

/// One backwards GKR layer verifier (exact circuit mirror of `dovetail-keccak-gkr/src/verify.rs`).
fn verify_layer_circuit<T: F128TranscriptCircuit>(
    tb: &mut TraceBuilder<'_>,
    tr: &mut T,
    pack_vars: usize,
    constants: &[u64],
    claim: &LayerClaimCircuit,
) -> LayerClaimCircuit {
    let one = tb.pub_const(F128::ONE);
    let zero = tb.pub_const(F128::ZERO);

    // 1. Product polynomial projection + iota contribution == claim.value
    let product = tr.next_scalars(tb, KECCAK_PRODUCT_BITS);
    let mut projected = zero;
    for c in 0..KECCAK_PRODUCT_BITS {
        let mut functional = zero;
        for i in 0..KECCAK_PACK {
            if (RMFE_PROJECT[i] >> c) & 1 == 1 {
                functional = tb.emit_f128_add(functional, claim.mu[i]);
            }
        }
        projected = tb.emit_f128_fma(functional, product[c], projected);
    }
    let pieces = eq_table_f128_circuit(tb, &claim.point[pack_vars..]);
    let mut iota = zero;
    for (&weight, &constant) in pieces.iter().zip(constants.iter()) {
        if constant == 0 {
            continue;
        }
        let mut lane_sum = zero;
        for z in 0..64 {
            if (constant >> z) & 1 == 1 {
                lane_sum = tb.emit_f128_add(lane_sum, claim.weights[z]);
            }
        }
        iota = tb.emit_f128_fma(weight, lane_sum, iota);
    }
    let mu_sum = sum_f128_circuit(tb, &claim.mu);
    let lhs = tb.emit_f128_fma(iota, mu_sum, projected);
    tb.assert_eq_wires(lhs, claim.value);

    // 2. Random product point s -> instance weights mu, kappa, and product(s)
    let s = tr.sample_at(tb, GkrDraw::ProductPoint);
    let mu = instance_weights_circuit(tb, s);
    let kappa = sum_f128_circuit(tb, &mu);
    let mut value = poly_eval_f128_circuit(tb, &product, s);

    // 3. Equality-factored sumcheck over pack and piece variables
    let mut scale = one;
    let mut point = Vec::with_capacity(claim.point.len());
    for &r in &claim.point {
        let message = read_eq_round_poly_circuit(tb, tr, 3, value, r);
        let rho = tr.sample_at(tb, GkrDraw::LayerRound);
        let eq_fac = {
            let r_plus_rho = tb.emit_f128_add(r, rho);
            tb.emit_f128_add(one, r_plus_rho)
        };
        let msg_rho = poly_eval_f128_circuit(tb, &message, rho);
        value = tb.emit_f128_mul(eq_fac, msg_rho);
        scale = tb.emit_f128_mul(scale, eq_fac);
        point.push(rho);
    }

    // 4. Local bit-position sumcheck (11 rounds, degree 4) + chi terminal check
    let (local, local_val) =
        plain_sumcheck_circuit(tb, tr, value, 4, KECCAK_LOCAL_VARS, GkrDraw::LayerRound);
    let t = tr.next_scalars(tb, 3);
    let eq_local = eq_table_f128_circuit(tb, &local);
    let w_dot = dot_f128_circuit(tb, &eq_local[..KECCAK_BITS], &claim.weights);
    let kappa_plus_t1 = tb.emit_f128_add(kappa, t[1]);
    let chi_prod = tb.emit_f128_mul(kappa_plus_t1, t[2]);
    let chi_val = tb.emit_f128_fma(kappa, t[0], chi_prod);
    let sw = tb.emit_f128_mul(scale, w_dot);
    let term_lhs = tb.emit_f128_mul(sw, chi_val);
    tb.assert_eq_wires(term_lhs, local_val);

    // 5. Batch t[0..3] with beta and pull weights back through linear_transpose
    let beta = tr.sample_at(tb, GkrDraw::LayerBatch);
    let mut pre_weights = Vec::with_capacity(KECCAK_BITS);
    for j in 0..KECCAK_BITS {
        let inner = tb.emit_f128_fma(beta, eq_local[keccak_along(j, 3)], eq_local[keccak_along(j, 4)]);
        let wj = tb.emit_f128_fma(beta, inner, eq_local[j]);
        pre_weights.push(wj);
    }
    let next_val = {
        let inner = tb.emit_f128_fma(beta, t[2], t[1]);
        tb.emit_f128_fma(beta, inner, t[0])
    };
    let next_weights = linear_transpose_f128_circuit(tb, &pre_weights);
    LayerClaimCircuit {
        value: next_val,
        mu,
        point,
        weights: next_weights,
    }
}

/// Closes a pending pack claim (4-round degree-3 instance sumcheck).
fn close_pending_circuit<T: F128TranscriptCircuit>(
    tb: &mut TraceBuilder<'_>,
    tr: &mut T,
    claim: PendingClaimCircuit,
) -> StateClaimCircuit {
    let (low, value) = plain_sumcheck_circuit(
        tb,
        tr,
        claim.value,
        3,
        KECCAK_INSTANCE_VARS,
        GkrDraw::SlotRound,
    );
    let target = tr.next_scalars(tb, 1)[0];
    let mu_eval = multilinear_eval_f128_circuit(tb, &claim.mu, &low);
    let lhs = tb.emit_f128_mul(mu_eval, target);
    tb.assert_eq_wires(lhs, value);
    let mut record = low;
    record.extend_from_slice(&claim.pack);
    StateClaimCircuit {
        record,
        weights: claim.weights,
        parts: claim.parts,
        value: target,
    }
}

/// Full in-circuit 12-layer `dovetail-keccak-gkr` chain reduction verifier.
///
/// Mirrors `dovetail_keccak_gkr::chain::verify_chain` verbatim for any `GkrChainParams`.
pub(crate) fn verify_keccak_gkr_chain_circuit<T: F128TranscriptCircuit>(
    tb: &mut TraceBuilder<'_>,
    tr: &mut T,
    params: GkrChainParams,
    n_log: usize,
    instance: &[WireId],
) -> ChainClaimsCircuit {
    assert_eq!(instance.len(), n_log);
    assert!(n_log >= 6 && n_log <= 16);

    let is_mldsa44 = params.hash_blocks == 7 && params.sampler_blocks == 1 && params.seed_lanes == 4;
    if is_mldsa44 {
        tr.observe_label(tb, b"dovetail/keccak-gkr/chain/v1");
    } else {
        tr.observe_label(tb, b"dovetail/keccak-gkr/wide-chain/v1");
    }
    tr.observe_const(tb, F128::new(n_log as u64, 0));
    tr.observe_const(tb, F128::new(KECCAK_LAYERS as u64, 0));
    tr.observe_const(tb, F128::new(params.piece_slots() as u64, 0));
    if !is_mldsa44 {
        tr.observe_const(tb, F128::new(params.hash_blocks as u64, 0));
        tr.observe_const(tb, F128::new(params.sampler_blocks as u64, 0));
        tr.observe_const(tb, F128::new(params.seed_lanes as u64, 0));
    }

    let pack_vars = n_log - KECCAK_INSTANCE_VARS;
    let free = tr.next_scalars(tb, params.free_lanes());
    let piece: Vec<WireId> = (0..params.piece_vars())
        .map(|_| tr.sample_at(tb, GkrDraw::Plain))
        .collect();
    let lane: Vec<WireId> = (0..KECCAK_LANE_VARS)
        .map(|idx| {
            if idx == 0 {
                tr.sample_at(tb, GkrDraw::LaneStart)
            } else {
                tr.sample_at(tb, GkrDraw::Plain)
            }
        })
        .collect();
    let top = tr.next_scalars(tb, 1)[0];

    let pieces = eq_table_f128_circuit(tb, &piece);
    let lanes = eq_table_f128_circuit(tb, &lane);
    let mut value = top;
    let mut free_idx = 0usize;
    for m in 0..params.pieces() {
        for l in params.committed_top_lanes(m)..KECCAK_LANES {
            let sent = free[free_idx];
            free_idx += 1;
            let pm_ll = tb.emit_f128_mul(pieces[m], lanes[l]);
            value = tb.emit_f128_fma(pm_ll, sent, value);
        }
    }
    debug_assert_eq!(free_idx, free.len());

    let mut point = Vec::with_capacity(pack_vars + piece.len());
    point.extend_from_slice(&instance[KECCAK_INSTANCE_VARS..]);
    point.extend_from_slice(&piece);

    let init_weights: Vec<WireId> = (0..KECCAK_BITS)
        .map(|j| {
            let x_z = tb.pub_const(F128::new(1u64 << (j % 64), 0));
            tb.emit_f128_mul(lanes[j / 64], x_z)
        })
        .collect();

    let mut claim = LayerClaimCircuit {
        value,
        mu: eq_table_f128_circuit(tb, &instance[..KECCAK_INSTANCE_VARS]),
        point,
        weights: init_weights,
    };

    let one = tb.pub_const(F128::ONE);
    let mut pending = Vec::with_capacity(params.boundaries() + 1);

    for step in 0..KECCAK_LAYERS {
        let constants: Vec<u64> = (0..params.piece_slots())
            .map(|m| {
                params
                    .scheduled_round(m, step)
                    .map_or(0, |(_, round)| KECCAK_RC[round])
            })
            .collect();
        claim = verify_layer_circuit(tb, tr, pack_vars, &constants, &claim);

        // Boundaries reached after this layer (all fall after step == 11)
        for crossing in 0..params.hash_pieces() {
            if let Some((permutation, 0)) = params.scheduled_round(crossing, step) {
                if permutation == 0 {
                    continue;
                }
                let side = tr.next_scalars(tb, 1)[0];
                let eq_pieces = eq_table_f128_circuit(tb, &claim.point[pack_vars..]);
                let (parts, factor) = if params.sampler_blocks > 0 && permutation + 1 == params.hash_blocks {
                    (
                        vec![
                            (GkrTable::Block(permutation), eq_pieces[crossing]),
                            (
                                GkrTable::SamplerInput,
                                eq_pieces[params.sampler_input_piece()],
                            ),
                        ],
                        one,
                    )
                } else {
                    (vec![(GkrTable::Block(permutation), one)], eq_pieces[crossing])
                };
                claim.value = tb.emit_f128_fma(factor, side, claim.value);
                pending.push(PendingClaimCircuit {
                    value: side,
                    mu: claim.mu.clone(),
                    pack: claim.point[..pack_vars].to_vec(),
                    weights: claim.weights.clone(),
                    parts,
                });
            }
        }
    }

    let eq_bottom_pieces = eq_table_f128_circuit(tb, &claim.point[pack_vars..]);
    let mut bottom_parts = Vec::new();
    for (p_idx, &w) in eq_bottom_pieces.iter().enumerate() {
        if p_idx >= params.pieces() {
            continue;
        }
        let table = if p_idx == 0 {
            GkrTable::Block(0)
        } else if p_idx < params.hash_pieces() {
            GkrTable::Cut(p_idx - 1)
        } else if p_idx == params.sampler_input_piece() {
            continue;
        } else {
            GkrTable::SamplerCut(p_idx - params.sampler_input_piece() - 1)
        };
        bottom_parts.push((table, w));
    }
    pending.push(PendingClaimCircuit {
        value: claim.value,
        mu: claim.mu,
        pack: claim.point[..pack_vars].to_vec(),
        weights: claim.weights,
        parts: bottom_parts,
    });

    let mut closed = Vec::with_capacity(pending.len());
    for p in pending {
        closed.push(close_pending_circuit(tb, tr, p));
    }
    let bottoms = closed.pop().expect("bottoms claim closed last");

    ChainClaimsCircuit {
        tops: TopClaimCircuit {
            instance: instance.to_vec(),
            piece,
            lane,
            value: top,
        },
        boundaries: closed,
        bottoms,
    }
}

/// In-circuit `BinaryBatch` verifier (mirror of `dovetail-verifier/src/hash.rs`):
/// batches multiple binary multilinear claims `(pt_i, val_i)` sharing `shared` low coordinates
/// into one single binary claim `(r_hash, v_h)` via degree-2 sumcheck in `GF(2^128)`.
#[allow(dead_code)]
pub(crate) fn verify_binary_batch_circuit<T: F128TranscriptCircuit>(
    tb: &mut TraceBuilder<'_>,
    tr: &mut T,
    shared: &[WireId],
    items: &[(Vec<WireId>, WireId)],
    scalars: &[WireId],
    rounds: usize,
) -> (Vec<WireId>, WireId) {
    assert_eq!(items.len(), scalars.len());
    let zero = tb.pub_const(F128::ZERO);
    let mut running = zero;
    for (&s, (_, val)) in scalars.iter().zip(items.iter()) {
        running = tb.emit_f128_fma(s, *val, running);
    }

    let mut r_batch = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let msg = tr.next_scalars(tb, 2);
        let c0 = msg[0];
        let c2 = msg[1];
        let r = tr.sample_at(tb, GkrDraw::LayerRound);
        let c1 = tb.emit_f128_add(running, c2);
        let inner = tb.emit_f128_fma(r, c2, c1);
        running = tb.emit_f128_fma(r, inner, c0);
        r_batch.push(r);
    }

    let v_h = tr.next_scalars(tb, 1)[0];
    let mut w_at_r = zero;
    for (&s, (pt, _)) in scalars.iter().zip(items.iter()) {
        let eq_v = eq_eval_f128_circuit(tb, pt, &r_batch);
        w_at_r = tb.emit_f128_fma(s, eq_v, w_at_r);
    }
    let lhs = tb.emit_f128_mul(v_h, w_at_r);
    tb.assert_eq_wires(lhs, running);

    let mut r_hash = Vec::with_capacity(shared.len() + r_batch.len());
    r_hash.extend_from_slice(shared);
    r_hash.extend_from_slice(&r_batch);
    (r_hash, v_h)
}

/// Circuit mirror of `fluxe_batch_statement::keccak_batch::KeccakHashLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub struct GkrHashLayoutCircuit {
    pub params: GkrChainParams,
    pub n_log: usize,
    pub blocks_off: usize,
    pub cuts_off: usize,
    pub seed_off: usize,
    pub sampler_cut_off: usize,
    pub sampler_cont_off: Option<usize>,
    pub sampler_second_cut_off: Option<usize>,
    pub sampler_out_off: usize,
    pub active_lanes_per_record: usize,
    pub lane_vars: usize,
    pub padded_lanes_per_record: usize,
    pub total_vars: usize,
}

#[allow(dead_code)]
impl GkrHashLayoutCircuit {
    pub const fn new(params: GkrChainParams, n_log: usize) -> Self {
        let mut cursor = 0usize;
        let blocks_off = cursor;
        cursor += params.hash_blocks * KECCAK_RATE_LANES;

        let cuts_off = cursor;
        cursor += params.cuts() * KECCAK_LANES;

        let seed_off = cursor;
        cursor += params.seed_lanes;

        let (sampler_cut_off, sampler_cont_off, sampler_second_cut_off, sampler_out_off) =
            if params.sampler_blocks == 0 {
                (0, None, None, 0)
            } else {
                let s_cut = cursor;
                cursor += KECCAK_LANES;
                let (cont, second) = if params.sampler_blocks == 2 {
                    let c = cursor;
                    cursor += KECCAK_LANES;
                    let s2 = cursor;
                    cursor += KECCAK_LANES;
                    (Some(c), Some(s2))
                } else {
                    (None, None)
                };
                let s_out = cursor;
                cursor += KECCAK_RATE_LANES;
                (s_cut, cont, second, s_out)
            };

        let active_lanes_per_record = cursor;
        let padded_lanes_per_record = active_lanes_per_record.next_power_of_two();
        let lane_vars = padded_lanes_per_record.ilog2() as usize;
        let total_vars = 6 + lane_vars + n_log;

        Self {
            params,
            n_log,
            blocks_off,
            cuts_off,
            seed_off,
            sampler_cut_off,
            sampler_cont_off,
            sampler_second_cut_off,
            sampler_out_off,
            active_lanes_per_record,
            lane_vars,
            padded_lanes_per_record,
            total_vars,
        }
    }

    #[inline]
    pub const fn table_span(&self, table: GkrTable) -> (usize, usize) {
        match table {
            GkrTable::Block(k) => (self.blocks_off + k * KECCAK_RATE_LANES, KECCAK_RATE_LANES),
            GkrTable::Cut(c) => (self.cuts_off + c * KECCAK_LANES, KECCAK_LANES),
            GkrTable::SamplerInput => (self.seed_off, self.params.seed_lanes),
            GkrTable::SamplerCut(0) => (self.sampler_cut_off, KECCAK_LANES),
            GkrTable::SamplerCut(1) => (self.sampler_cont_off.expect("sampler_blocks == 2"), KECCAK_LANES),
            GkrTable::SamplerCut(2) => (
                self.sampler_second_cut_off.expect("sampler_blocks == 2"),
                KECCAK_LANES,
            ),
            GkrTable::SamplerCut(_) => panic!("unsupported sampler cut"),
        }
    }

    #[inline]
    pub const fn top_span(&self, piece: usize) -> Option<(usize, usize)> {
        let p = self.params;
        if piece < p.cuts() {
            Some((self.cuts_off + piece * KECCAK_LANES, KECCAK_LANES))
        } else if piece + 1 == p.hash_pieces() {
            Some((self.seed_off, p.seed_lanes))
        } else if p.sampler_blocks > 0 && piece == p.sampler_input_piece() {
            Some((self.sampler_cut_off, KECCAK_LANES))
        } else if p.sampler_blocks == 2 && piece == p.sampler_input_piece() + 1 {
            Some((self.sampler_cont_off.expect("sampler_blocks == 2"), KECCAK_LANES))
        } else if p.sampler_blocks == 2 && piece == p.sampler_input_piece() + 2 {
            Some((
                self.sampler_second_cut_off.expect("sampler_blocks == 2"),
                KECCAK_LANES,
            ))
        } else if p.sampler_blocks > 0 && piece == p.sampler_output_piece() {
            Some((self.sampler_out_off, KECCAK_RATE_LANES))
        } else {
            None
        }
    }

    pub const fn sampler_input_padding_lanes(&self) -> [u64; KECCAK_LANES] {
        let mut pad = [0u64; KECCAK_LANES];
        pad[self.params.seed_lanes] ^= 0x1fu64;
        pad[KECCAK_RATE_LANES - 1] ^= 0x8000_0000_0000_0000u64;
        pad
    }
}

/// Output of [`verify_keccak_batch_circuit`].
#[allow(dead_code)]
pub(crate) struct KeccakBatchCircuitOutput {
    pub point_lsb: Vec<WireId>,
    pub value: WireId,
    pub chain_claims: ChainClaimsCircuit,
}

/// Full in-circuit verifier mirroring `fluxe_batch_statement::keccak_batch::verify_keccak_gkr_and_batch`.
///
/// Uses factored `eq_bit (64) ⊗ eq_slot (2^lane_vars)` evaluation for the terminal weight check
/// (`~6,700` `F128TowerMul`s vs `~82,000` dense!).
#[allow(dead_code)]
pub(crate) fn verify_keccak_batch_circuit(
    tb: &mut TraceBuilder<'_>,
    ks: &mut KeccakSpongeCircuit,
    layout: &GkrHashLayoutCircuit,
    gkr_messages: &[F128],
    batch_rounds: &[[F128; 2]],
    v_h_val: F128,
) -> KeccakBatchCircuitOutput {
    assert_eq!(batch_rounds.len(), layout.total_vars);

    // 1. Absorb 32-byte layout header (matches `absorb_layout_header` -> `public_bytes`).
    let p = layout.params;
    let mut header = [0u8; 32];
    header[0..4].copy_from_slice(&(layout.n_log as u32).to_le_bytes());
    header[4..8].copy_from_slice(&(p.hash_blocks as u32).to_le_bytes());
    header[8..12].copy_from_slice(&(p.sampler_blocks as u32).to_le_bytes());
    header[12..16].copy_from_slice(&(p.seed_lanes as u32).to_le_bytes());
    header[16..20].copy_from_slice(&(layout.lane_vars as u32).to_le_bytes());
    header[20..24].copy_from_slice(&(layout.total_vars as u32).to_le_bytes());
    ks.absorb_public_bytes(tb, &header);

    // 2. Sample `instance` and run 12-layer `dovetail-keccak-gkr` verifier on `AkitaSpongeGf128Circuit`.
    let chain_claims = {
        let mut ch = AkitaSpongeGf128Circuit::new(ks, gkr_messages);
        let instance = ch.sample_gf128_vec(tb, layout.n_log);
        let claims = verify_keccak_gkr_chain_circuit(tb, &mut ch, p, layout.n_log, &instance);
        assert_eq!(ch.cursor, gkr_messages.len(), "unread Keccak-GKR messages");
        claims
    };

    // 3. Batch `TopClaim` + `boundaries` + `bottoms` via degree-2 sumcheck in `GF(2^128)`.
    let num_claims = 2 + chain_claims.boundaries.len();
    let pad_lanes = layout.sampler_input_padding_lanes();
    let zero = tb.pub_const(F128::ZERO);

    // Compute per-claim committed targets (XORing out any fixed public SamplerInput padding).
    let mut claim_targets = Vec::with_capacity(num_claims);
    claim_targets.push(chain_claims.tops.value);
    for sc in chain_claims
        .boundaries
        .iter()
        .chain(std::iter::once(&chain_claims.bottoms))
    {
        let mut target = sc.value;
        for &(table, scale) in &sc.parts {
            if table == GkrTable::SamplerInput {
                let mut pad_w = zero;
                for l in p.seed_lanes..KECCAK_LANES {
                    let mut word = pad_lanes[l];
                    while word != 0 {
                        let b = word.trailing_zeros() as usize;
                        pad_w = tb.emit_f128_add(pad_w, sc.weights[l * 64 + b]);
                        word &= word - 1;
                    }
                }
                target = tb.emit_f128_fma(scale, pad_w, target);
            }
        }
        claim_targets.push(target);
    }

    let mut ch = AkitaSpongeGf128Circuit::new(ks, &[]);
    let alphas = ch.sample_gf128_vec(tb, num_claims);

    let mut running = zero;
    for (&target, &alpha) in claim_targets.iter().zip(&alphas) {
        running = tb.emit_f128_fma(alpha, target, running);
    }

    let mut point_lsb = Vec::with_capacity(layout.total_vars);
    for &[c0_v, c2_v] in batch_rounds {
        let c0 = tb.new_wire(c0_v);
        ch.observe_wire(tb, c0);
        let c2 = tb.new_wire(c2_v);
        ch.observe_wire(tb, c2);
        let r = ch.sample_gf128(tb);
        let c1 = tb.emit_f128_add(running, c2);
        let inner = tb.emit_f128_fma(r, c2, c1);
        running = tb.emit_f128_fma(r, inner, c0);
        point_lsb.push(r);
    }

    let v_h = tb.new_wire(v_h_val);
    ch.observe_wire(tb, v_h);

    // 4. Factored terminal weight check: `r_local = (r_bit[0..6], r_slot[0..lane_vars])`, `r_rec`.
    let local_vars = 6 + layout.lane_vars;
    let (r_local, r_rec) = point_lsb.split_at(local_vars);
    let eq_bit = eq_table_f128_circuit(tb, &r_local[..6]);
    let eq_slot = eq_table_f128_circuit(tb, &r_local[6..]);

    let mut total_w = zero;

    // 4a. TopClaim contribution (factored across `word_dot`, `eq_piece`, `eq_lane`, `eq_slot`)
    {
        let eq_rec = eq_eval_f128_circuit(tb, &chain_claims.tops.instance, r_rec);
        let eq_piece = eq_table_f128_circuit(tb, &chain_claims.tops.piece);
        let eq_lane = eq_table_f128_circuit(tb, &chain_claims.tops.lane);
        let mut word_dot = zero;
        for b in 0..64 {
            let x_b = tb.pub_const(F128::new(1u64 << b, 0));
            word_dot = tb.emit_f128_fma(eq_bit[b], x_b, word_dot);
        }
        let mut top_slot_sum = zero;
        for m in 0..p.pieces() {
            if let Some((lane_off, cnt)) = layout.top_span(m) {
                let mut lane_acc = zero;
                for l in 0..cnt {
                    lane_acc = tb.emit_f128_fma(eq_lane[l], eq_slot[lane_off + l], lane_acc);
                }
                top_slot_sum = tb.emit_f128_fma(eq_piece[m], lane_acc, top_slot_sum);
            }
        }
        let local_dot = tb.emit_f128_mul(word_dot, top_slot_sum);
        let alpha_rec = tb.emit_f128_mul(alphas[0], eq_rec);
        total_w = tb.emit_f128_fma(alpha_rec, local_dot, total_w);
    }

    // 4b. StateClaims (`boundaries` + `bottoms`)
    for (idx, sc) in chain_claims
        .boundaries
        .iter()
        .chain(std::iter::once(&chain_claims.bottoms))
        .enumerate()
    {
        let eq_rec = eq_eval_f128_circuit(tb, &sc.record, r_rec);
        // Compute max lane count referenced by `sc.parts` so we only dot active lanes!
        let max_lanes = sc
            .parts
            .iter()
            .map(|&(t, _)| layout.table_span(t).1)
            .max()
            .unwrap_or(0);
        let mut lane_dots = Vec::with_capacity(max_lanes);
        for l in 0..max_lanes {
            let mut acc = zero;
            let base = l * 64;
            for b in 0..64 {
                acc = tb.emit_f128_fma(sc.weights[base + b], eq_bit[b], acc);
            }
            lane_dots.push(acc);
        }
        let mut local_dot = zero;
        for &(table, scale) in &sc.parts {
            let (lane_off, cnt) = layout.table_span(table);
            let mut part_acc = zero;
            for l in 0..cnt {
                part_acc = tb.emit_f128_fma(lane_dots[l], eq_slot[lane_off + l], part_acc);
            }
            local_dot = tb.emit_f128_fma(scale, part_acc, local_dot);
        }
        let alpha_rec = tb.emit_f128_mul(alphas[1 + idx], eq_rec);
        total_w = tb.emit_f128_fma(alpha_rec, local_dot, total_w);
    }

    let lhs = tb.emit_f128_mul(v_h, total_w);
    tb.assert_eq_wires(lhs, running);

    KeccakBatchCircuitOutput {
        point_lsb,
        value: v_h,
        chain_claims,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{PreparedStageB, debug_check_wiring_values, prove_cpu, verify_cpu};
    use crate::circuit::{BuildMode, PqTables};
    use crate::tables::WeightCrtTable;

    /// Simple deterministic in-circuit Keccak-f[1600] transcript for unit-testing `verify_keccak_gkr_chain_circuit`
    /// and `verify_binary_batch_circuit` with real `Flock` prove/verify + fault injection.
    struct SimpleF128Transcript {
        /// Current 1600-bit Keccak state as 13 packed `F128` wires.
        state: [WireId; 13],
        messages: Vec<F128>,
        cursor: usize,
    }

    impl SimpleF128Transcript {
        fn new(tb: &mut TraceBuilder<'_>, messages: Vec<F128>) -> Self {
            let zero = tb.pub_const(F128::ZERO);
            Self {
                state: [zero; 13],
                messages,
                cursor: 0,
            }
        }

        fn absorb_f128(&mut self, tb: &mut TraceBuilder<'_>, x: WireId) {
            self.state[0] = tb.emit_f128_add(self.state[0], x);
            self.state = tb.emit_keccak(&self.state);
        }
    }

    impl F128TranscriptCircuit for SimpleF128Transcript {
        fn observe_label(&mut self, tb: &mut TraceBuilder<'_>, label: &[u8]) {
            let mut buf = [0u8; 16];
            let n = label.len().min(16);
            buf[..n].copy_from_slice(&label[..n]);
            let w = tb.pub_const(F128::new(
                u64::from_le_bytes(buf[0..8].try_into().unwrap()),
                u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            ));
            self.absorb_f128(tb, w);
        }

        fn observe_const(&mut self, tb: &mut TraceBuilder<'_>, val: F128) {
            let w = tb.pub_const(val);
            self.absorb_f128(tb, w);
        }

        fn next_scalars(&mut self, tb: &mut TraceBuilder<'_>, n: usize) -> Vec<WireId> {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let val = self.messages[self.cursor];
                self.cursor += 1;
                let w = tb.new_wire(val);
                self.absorb_f128(tb, w);
                out.push(w);
            }
            out
        }

        fn sample_at(&mut self, tb: &mut TraceBuilder<'_>, _draw: GkrDraw) -> WireId {
            let out = self.state[0];
            self.state = tb.emit_keccak(&self.state);
            out
        }
    }

    #[test]
    fn test_binary_batch_circuit_flock_prove_verify_and_fault_injection() {
        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();

        // Synthetic 4-variable binary table U: 2 shared vars + 2 batch vars (16 bits).
        let table_bits: [bool; 16] = [
            true, false, true, true, false, true, false, false, true, true, false, true, false,
            false, true, true,
        ];
        let shared = [F128::new(0x1111, 0x2222), F128::new(0x3333, 0x4444)];
        let pts = [
            vec![F128::new(0x5555, 0x6666), F128::new(0x7777, 0x8888)],
            vec![F128::new(0x9999, 0xaaaa), F128::new(0xbbbb, 0xcccc)],
        ];
        let scalars = [F128::new(0xdead, 0xbeef), F128::new(0xcafe, 0xbabe)];

        let eval_u = |pt: &[F128]| -> F128 {
            let mut eq = vec![F128::ONE];
            for &r in pt {
                let len = eq.len();
                eq.resize(len * 2, F128::ZERO);
                for j in 0..len {
                    let hi = eq[j] * r;
                    eq[j + len] = hi;
                    eq[j] = eq[j] + hi;
                }
            }
            let mut acc = F128::ZERO;
            for (i, &b) in table_bits.iter().enumerate() {
                if b {
                    acc = acc + eq[i];
                }
            }
            acc
        };
        let vals = [
            eval_u(&[shared[0], shared[1], pts[0][0], pts[0][1]]),
            eval_u(&[shared[0], shared[1], pts[1][0], pts[1][1]]),
        ];

        // Compute honest prover sumcheck messages for `sum_{x in {0,1}^2} U(shared, x) * (s0*eq(pt0, x) + s1*eq(pt1, x))`
        let eq_tbl = |pt: &[F128]| -> Vec<F128> {
            let mut t = vec![F128::ONE];
            for &r in pt {
                let len = t.len();
                t.resize(len * 2, F128::ZERO);
                for j in 0..len {
                    let hi = t[j] * r;
                    t[j + len] = hi;
                    t[j] = t[j] + hi;
                }
            }
            t
        };
        let eq_shared = eq_tbl(&shared);
        let mut f_evals = vec![F128::ZERO; 4];
        for x in 0..4 {
            let mut acc = F128::ZERO;
            for s in 0..4 {
                if table_bits[s + 4 * x] {
                    acc = acc + eq_shared[s];
                }
            }
            f_evals[x] = acc;
        }
        let eq_p0 = eq_tbl(&pts[0]);
        let eq_p1 = eq_tbl(&pts[1]);
        let mut g_evals: Vec<F128> = (0..4)
            .map(|x| scalars[0] * eq_p0[x] + scalars[1] * eq_p1[x])
            .collect();

        // Simulate SimpleF128Transcript natively to produce exact proof messages
        let mut st = [0u64; 25];
        let absorb_nat = |st: &mut [u64; 25], x: F128| {
            st[0] ^= x.lo;
            st[1] ^= x.hi;
            crate::tables::keccak_f1600_native(st);
        };
        let sample_nat = |st: &mut [u64; 25]| -> F128 {
            let out = F128::new(st[0], st[1]);
            crate::tables::keccak_f1600_native(st);
            out
        };

        let mut proof_msgs = Vec::new();
        for _round in 0..2 {
            let half = f_evals.len() / 2;
            let mut c0 = F128::ZERO;
            let mut c2 = F128::ZERO;
            for j in 0..half {
                let f0 = f_evals[2 * j];
                let f1 = f_evals[2 * j + 1];
                let g0 = g_evals[2 * j];
                let g1 = g_evals[2 * j + 1];
                c0 = c0 + f0 * g0;
                c2 = c2 + (f0 + f1) * (g0 + g1);
            }
            proof_msgs.push(c0);
            absorb_nat(&mut st, c0);
            proof_msgs.push(c2);
            absorb_nat(&mut st, c2);
            let r = sample_nat(&mut st);
            let mut nf = Vec::with_capacity(half);
            let mut ng = Vec::with_capacity(half);
            for j in 0..half {
                nf.push(f_evals[2 * j] + r * (f_evals[2 * j] + f_evals[2 * j + 1]));
                ng.push(g_evals[2 * j] + r * (g_evals[2 * j] + g_evals[2 * j + 1]));
            }
            f_evals = nf;
            g_evals = ng;
        }
        let v_h = f_evals[0];
        proof_msgs.push(v_h);

        let build = |msgs: Vec<F128>, mode: BuildMode| {
            let mut tb = TraceBuilder::new_with_mode(&wcrt, mode);
            let mut tr = SimpleF128Transcript::new(&mut tb, msgs);
            let shared_w: Vec<WireId> = shared.iter().map(|&v| tb.pub_input(v)).collect();
            let items_w: Vec<(Vec<WireId>, WireId)> = pts
                .iter()
                .zip(vals.iter())
                .map(|(pt, &val)| {
                    let pt_w: Vec<WireId> = pt.iter().map(|&v| tb.pub_input(v)).collect();
                    let val_w = tb.pub_input(val);
                    (pt_w, val_w)
                })
                .collect();
            let scalars_w: Vec<WireId> = scalars.iter().map(|&v| tb.pub_input(v)).collect();
            let (_r_hash, got_vh) =
                verify_binary_batch_circuit(&mut tb, &mut tr, &shared_w, &items_w, &scalars_w, 2);
            let exp_vh = tb.pub_input(v_h);
            tb.assert_eq_wires(got_vh, exp_vh);
            tb.finish(1, Vec::new())
        };

        // 1. Honest BinaryBatch proof verifies!
        let honest = build(proof_msgs.clone(), BuildMode::Honest);
        assert_eq!(honest.violations, 0);
        let prepared = PreparedStageB::compile(&tables, honest);
        debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle).expect("honest BinaryBatch proof must verify");

        // 2. Tamper sumcheck round-0 c0 -> MUST be rejected!
        let mut forged = proof_msgs;
        forged[0] = forged[0] + F128::ONE;
        let bad_trace = build(forged, BuildMode::Lenient);
        assert!(bad_trace.violations > 0);
        let bad_prep = PreparedStageB::compile(&tables, bad_trace);
        let (bad_bundle, _) = prove_cpu(&tables, &bad_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_bundle).is_err(),
            "forged BinaryBatch round accepted!"
        );
    }

    #[test]
    fn test_linear_transpose_f128_adjoint_in_circuit() {
        let wcrt = WeightCrtTable::new();
        let mut rng = 0x1122_3344_5566_7788u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let a: Vec<bool> = (0..KECCAK_BITS).map(|_| (next() & 1) != 0).collect();
        let w: Vec<F128> = (0..KECCAK_BITS).map(|_| F128::new(next(), next())).collect();

        // Forward Keccak linear map on boolean state `a`
        let mut c = [false; 320];
        for x in 0..5 {
            for z in 0..64 {
                c[64 * x + z] = (0..5).fold(false, |acc, y| acc ^ a[64 * (x + 5 * y) + z]);
            }
        }
        let mut d = [false; 320];
        for x in 0..5 {
            for z in 0..64 {
                d[64 * x + z] = c[64 * ((x + 4) % 5) + z] ^ c[64 * ((x + 1) % 5) + (z + 63) % 64];
            }
        }
        let mut u = vec![false; KECCAK_BITS];
        for lane in 0..KECCAK_LANES {
            let rot = KECCAK_RHO[lane];
            for z in 0..64 {
                u[64 * KECCAK_PI[lane] + (z + rot) % 64] = a[64 * lane + z] ^ d[64 * (lane % 5) + z];
            }
        }
        let lhs = w
            .iter()
            .zip(&u)
            .fold(F128::ZERO, |acc, (&wi, &ui)| if ui { acc + wi } else { acc });

        let mut tb = TraceBuilder::new_with_mode(&wcrt, BuildMode::Honest);
        let w_wires: Vec<WireId> = w.iter().map(|&v| tb.new_wire(v)).collect();
        let wt_wires = linear_transpose_f128_circuit(&mut tb, &w_wires);
        let rhs = wt_wires.iter().zip(&a).fold(F128::ZERO, |acc, (&wti, &ai)| {
            if ai {
                acc + tb.wires[wti.0 as usize].val
            } else {
                acc
            }
        });
        assert_eq!(lhs, rhs, "in-circuit linear_transpose adjoint mismatch!");
        assert_eq!(tb.xor_rows.len(), 3200, "expected exactly 3,200 Word64Xor rows");
    }

    /// Native twin of `SimpleF128Transcript` implementing `dovetail_keccak_gkr::Challenger`
    /// so we can generate a 100% REAL 12-layer `dovetail-keccak-gkr` proof and verify it
    /// end-to-end inside `verify_keccak_gkr_chain_circuit` + full Flock prove/verify!
    #[derive(Clone)]
    struct NativeSimpleChallenger {
        state: [u64; 25],
    }

    impl NativeSimpleChallenger {
        fn new() -> Self {
            Self { state: [0u64; 25] }
        }
        fn absorb_f128(&mut self, lo: u64, hi: u64) {
            self.state[0] ^= lo;
            self.state[1] ^= hi;
            crate::tables::keccak_f1600_native(&mut self.state);
        }
    }

    impl dovetail_keccak_gkr::Challenger for NativeSimpleChallenger {
        fn observe_label(&mut self, label: &[u8]) {
            let mut buf = [0u8; 16];
            let n = label.len().min(16);
            buf[..n].copy_from_slice(&label[..n]);
            self.absorb_f128(
                u64::from_le_bytes(buf[0..8].try_into().unwrap()),
                u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            );
        }

        fn observe(&mut self, x: dovetail_keccak_gkr::F) {
            let [lo, hi] = x.limbs();
            self.absorb_f128(lo, hi);
        }

        fn sample(&mut self) -> dovetail_keccak_gkr::F {
            let out = dovetail_keccak_gkr::F::new(self.state[0], self.state[1]);
            crate::tables::keccak_f1600_native(&mut self.state);
            out
        }

        fn sample_at(&mut self, _draw: dovetail_keccak_gkr::Draw) -> dovetail_keccak_gkr::F {
            self.sample()
        }
    }

    #[test]
    fn test_real_12layer_keccak_gkr_chain_flock_prove_verify_and_fault_injection() {
        use dovetail_keccak_gkr::chain::{ChainShape, ChainWitness, prove_chain, verify_chain};
        use dovetail_keccak_gkr::{Challenger as _, F as DGF};

        let n_log = 6usize; // 64 records (minimum valid ChainShape)
        let n = 1usize << n_log;
        let shape = ChainShape::new(n_log).expect("ML-DSA-44 64-record shape");
        let params = GkrChainParams::new(7, 1, 4);

        // Generate 64 real 8-permutation SHAKE256 chains (7 challenge absorbs + 1 sampler perm)
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut inputs = Vec::with_capacity(n * 8);
        for _rec in 0..n {
            let mut st = [0u64; 25];
            for blk in 0..7 {
                for lane in 0..17 {
                    st[lane] ^= next();
                }
                inputs.push(st);
                crate::tables::keccak_f1600_native(&mut st);
                let _ = blk;
            }
            let mut samp = [0u64; 25];
            samp[0..4].copy_from_slice(&st[0..4]);
            samp[4] = 0x1f;
            samp[16] = 1u64 << 63;
            inputs.push(samp);
        }

        let witness = ChainWitness::generate(shape, &inputs).expect("ChainWitness");
        let mut base = NativeSimpleChallenger::new();
        base.observe_label(b"gkr-e2e-test");
        let instance_dgf: Vec<DGF> = (0..n_log).map(|_| base.sample()).collect();
        let instance_f128: Vec<F128> = instance_dgf
            .iter()
            .map(|&x| {
                let [lo, hi] = x.limbs();
                F128::new(lo, hi)
            })
            .collect();

        let mut pc = base.clone();
        let (messages_dgf, prover_claims) =
            prove_chain(&mut pc, &witness, &instance_dgf).expect("prove_chain");
        let mut vc = base.clone();
        let ref_claims = verify_chain(&mut vc, shape, &instance_dgf, &messages_dgf)
            .expect("native verify_chain");
        assert_eq!(ref_claims, prover_claims);

        let messages_f128: Vec<F128> = messages_dgf
            .iter()
            .map(|&x| {
                let [lo, hi] = x.limbs();
                F128::new(lo, hi)
            })
            .collect();
        let to_f128 = |x: DGF| {
            let [lo, hi] = x.limbs();
            F128::new(lo, hi)
        };

        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();

        let build = |msgs: Vec<F128>, mode: BuildMode| {
            let mut tb = TraceBuilder::new_with_mode(&wcrt, mode);
            let mut tr = SimpleF128Transcript::new(&mut tb, msgs);
            // Replay exact base transcript before verify_keccak_gkr_chain_circuit
            tr.observe_label(&mut tb, b"gkr-e2e-test");
            let inst_w: Vec<WireId> = (0..n_log)
                .map(|_| tr.sample_at(&mut tb, GkrDraw::Plain))
                .collect();
            for (i, &w) in inst_w.iter().enumerate() {
                let exp = tb.pub_input(instance_f128[i]);
                tb.assert_eq_wires(w, exp);
            }

            let claims = verify_keccak_gkr_chain_circuit(&mut tb, &mut tr, params, n_log, &inst_w);
            assert_eq!(tr.cursor, tr.messages.len(), "all GKR proof messages consumed");

            // Bind returned claims to native reference claims as public outputs!
            let exp_top = tb.pub_input(to_f128(ref_claims.tops.value));
            tb.assert_eq_wires(claims.tops.value, exp_top);
            let exp_bot = tb.pub_input(to_f128(ref_claims.bottoms.value));
            tb.assert_eq_wires(claims.bottoms.value, exp_bot);
            for (got_b, exp_b) in claims.boundaries.iter().zip(ref_claims.boundaries.iter()) {
                let ev = tb.pub_input(to_f128(exp_b.value));
                tb.assert_eq_wires(got_b.value, ev);
            }
            tb.finish(n, Vec::new())
        };

        // 1. Honest 12-layer Keccak-GKR verifier trace: check wiring + Flock prove & verify!
        let honest = build(messages_f128.clone(), BuildMode::Honest);
        assert_eq!(honest.violations, 0);
        let prepared = PreparedStageB::compile(&tables, honest);
        eprintln!(
            "[Real 12-layer Keccak-GKR N=64] dense_words={} ({:.2}M) dense_m={} f128_muls={} xors={} keccaks={}",
            prepared.geometry.dense_words,
            prepared.geometry.dense_words as f64 / 1e6,
            prepared.geometry.dense_m,
            prepared.trace.f128_tower_mul_rows.len(),
            prepared.trace.xor_rows.len(),
            prepared.trace.keccak_rows.len(),
        );
        debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle)
            .expect("honest 12-layer Keccak-GKR Flock proof must verify");

        // 2. Fault injection: forge a Keccak-GKR layer round message -> Flock MUST reject!
        let mut forged = messages_f128;
        let mid = forged.len() / 2;
        forged[mid] = forged[mid] + F128::ONE;
        let bad_trace = build(forged, BuildMode::Lenient);
        assert!(bad_trace.violations > 0, "forged Keccak-GKR round must violate circuit");
        let bad_prep = PreparedStageB::compile(&tables, bad_trace);
        let (bad_bundle, _) = prove_cpu(&tables, &bad_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_bundle).is_err(),
            "forged 12-layer Keccak-GKR proof was accepted!"
        );
    }

    #[test]
    fn test_fluxe_v2_keccak_batch_akita_sponge_circuit_e2e_and_fault_injection() {
        use dovetail_keccak_gkr::chain::{ChainParams, ChainShape, ChainWitness, RATE_LANES};
        use fluxe_batch_statement::keccak_batch::{
            KeccakHashLayout, build_shake256_chain_inputs, prove_keccak_gkr_and_batch,
            verify_keccak_gkr_and_batch,
        };

        let tables = PqTables::new();
        let wcrt = WeightCrtTable::new();
        let n_log = 6usize;
        let n = 1usize << n_log;
        let shape = ChainShape::with_params(n_log, ChainParams::FLUXE_V2).unwrap();
        let layout = KeccakHashLayout::new(shape).unwrap();

        // Build deterministic 4-block SHAKE-256 inputs for all N = 64 records.
        let mut rate_blocks = vec![[[0u64; RATE_LANES]; 9]; n];
        for (rec, blocks) in rate_blocks.iter_mut().enumerate() {
            for b in 0..4 {
                for l in 0..RATE_LANES {
                    blocks[b][l] = ((rec as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                        ^ ((b as u64) << 32)
                        ^ (l as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
                }
            }
        }
        let inputs = build_shake256_chain_inputs(ChainParams::FLUXE_V2, &rate_blocks, n);
        let witness = ChainWitness::generate(shape, &inputs).unwrap();
        let g_hash = layout.pack_witness(&witness).unwrap();

        // Build locked Wave-2 session: "FLUXE-PQ-STAGEA-V2" || N (u64 LE) || D_pub (32 B)
        let d_pub: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(17).wrapping_add(5));
        let mut session_v2 = Vec::with_capacity(58);
        session_v2.extend_from_slice(b"FLUXE-PQ-STAGEA-V2");
        session_v2.extend_from_slice(&(n as u64).to_le_bytes());
        session_v2.extend_from_slice(&d_pub);

        let mut p_chan = akita_transcript::new_prover_channel(&session_v2);
        let (proof, p_res) =
            prove_keccak_gkr_and_batch(&mut p_chan, &layout, &witness, &g_hash).unwrap();
        let narg = p_chan.narg_string().to_vec();
        let mut v_chan = akita_transcript::new_verifier_channel(&session_v2, &narg);
        let v_res = verify_keccak_gkr_and_batch(&mut v_chan, &layout, &proof).unwrap();
        assert_eq!(p_res.point_lsb, v_res.point_lsb);
        assert_eq!(p_res.value, v_res.value);

        let to_f128 = |x: dovetail_keccak_gkr::F| -> F128 {
            let b = x.to_le_bytes();
            F128::new(
                u64::from_le_bytes(b[0..8].try_into().unwrap()),
                u64::from_le_bytes(b[8..16].try_into().unwrap()),
            )
        };
        let gkr_f128: Vec<F128> = proof.gkr_messages.iter().map(|&x| to_f128(x)).collect();
        let rounds_f128: Vec<[F128; 2]> = proof
            .batch_rounds
            .iter()
            .map(|&[a, b]| [to_f128(a), to_f128(b)])
            .collect();
        let vh_f128 = to_f128(proof.v_h);
        let exp_pt: Vec<F128> = v_res.point_lsb.iter().map(|&x| to_f128(x)).collect();

        let circ_layout = GkrHashLayoutCircuit::new(GkrChainParams::FLUXE_V2, n_log);
        assert_eq!(circ_layout.total_vars, layout.total_vars);
        assert_eq!(circ_layout.lane_vars, layout.lane_vars);
        assert_eq!(circ_layout.padded_lanes_per_record, layout.padded_lanes_per_record);

        let build = |gkr_m: &[F128], r_m: &[[F128; 2]], vh: F128, mode: BuildMode| {
            let mut tb = TraceBuilder::new_with_mode(&wcrt, mode);
            let d_pub_w = [
                tb.pub_input(F128::new(
                    u64::from_le_bytes(d_pub[0..8].try_into().unwrap()),
                    u64::from_le_bytes(d_pub[8..16].try_into().unwrap()),
                )),
                tb.pub_input(F128::new(
                    u64::from_le_bytes(d_pub[16..24].try_into().unwrap()),
                    u64::from_le_bytes(d_pub[24..32].try_into().unwrap()),
                )),
            ];
            let mut ks = KeccakSpongeCircuit::new_standalone_verifier_with_v2_session(&mut tb, n, d_pub_w);
            let out = verify_keccak_batch_circuit(&mut tb, &mut ks, &circ_layout, gkr_m, r_m, vh);
            for (got, &exp) in out.point_lsb.iter().zip(&exp_pt) {
                let ew = tb.pub_input(exp);
                tb.assert_eq_wires(*got, ew);
            }
            let ev = tb.pub_input(vh_f128);
            tb.assert_eq_wires(out.value, ev);
            tb.finish(n, Vec::new())
        };

        let honest = build(&gkr_f128, &rounds_f128, vh_f128, BuildMode::Honest);
        assert_eq!(honest.violations, 0);
        let prepared = PreparedStageB::compile(&tables, honest);
        eprintln!(
            "[FLUXE_V2 Keccak-GKR + BinaryBatch N=64] dense_words={} ({:.2}M) dense_m={} f128_muls={} xors={} keccaks={}",
            prepared.geometry.dense_words,
            prepared.geometry.dense_words as f64 / 1e6,
            prepared.geometry.dense_m,
            prepared.trace.f128_tower_mul_rows.len(),
            prepared.trace.xor_rows.len(),
            prepared.trace.keccak_rows.len(),
        );
        debug_check_wiring_values(&tables, &prepared);
        let (bundle, _) = prove_cpu(&tables, &prepared);
        verify_cpu(&tables, &prepared, &bundle)
            .expect("honest FLUXE_V2 Keccak-GKR + BinaryBatch Flock proof must verify");

        // Fault injection: forge a BinaryBatch round -> Flock MUST reject!
        let mut bad_rounds = rounds_f128.clone();
        bad_rounds[3][0] = bad_rounds[3][0] + F128::ONE;
        let bad_trace = build(&gkr_f128, &bad_rounds, vh_f128, BuildMode::Lenient);
        assert!(bad_trace.violations > 0, "forged BinaryBatch round must violate circuit");
        let bad_prep = PreparedStageB::compile(&tables, bad_trace);
        let (bad_bundle, _) = prove_cpu(&tables, &bad_prep);
        assert!(
            verify_cpu(&tables, &prepared, &bad_bundle).is_err(),
            "forged BinaryBatch proof was accepted!"
        );
    }
}
