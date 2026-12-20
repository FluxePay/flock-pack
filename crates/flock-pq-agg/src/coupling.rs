//! Cross-system coupling constants, `W_w` 62-bit slot packing, client 2-stage
//! `BLAKE3` Fiat-Shamir transcript, `"FLUXE-PQ-LINK-V1"` dual-point derivation,
//! factored $\hat{W}$ evaluation, and Stage-A/Stage-B boundary payloads matching
//! `PROTOCOL_CONTRACT.md` (`pq-wire`).

use serde::{Deserialize, Serialize};

use crate::tables::{
    FP64_MODULUS, fp64_add, fp64_canonical, fp64_ext2_add, fp64_ext2_mul, fp64_ext2_sub,
    fp64_from_u64,
};

pub const PROTOCOL_VERSION: u8 = 1;
pub const BATCH_SIZE: usize = 65_536;
pub const WORDS_PER_SLOT: usize = 128;
pub const TOTAL_W_WORDS: usize = BATCH_SIZE * WORDS_PER_SLOT; // 2^23 = 8,388,608
pub const W_LIMB_BITS: usize = 62;
pub const W_LIMB_MASK: u64 = (1u64 << W_LIMB_BITS) - 1;

pub const H_LAT_COEFFS: usize = 32;
pub const H_LAT_BYTES: usize = H_LAT_COEFFS * 8; // 256 B
pub const PUBLIC_INPUTS_BYTES: usize = 168;
pub const CHALLENGE_TRITS: usize = 64;
pub const CHALLENGE_BYTES: usize = 16;
pub const CHALLENGE_HAMMING_WEIGHT: usize = 24;
pub const Z_DIGEST_BYTES: usize = 32;

pub const SLOT_WORD_HEADER: usize = 0;
pub const SLOT_WORD_PUB_START: usize = 1;
pub const SLOT_WORD_PUB_LEN: usize = 22;
pub const SLOT_WORD_HLAT_START: usize = 23;
pub const SLOT_WORD_HLAT_LEN: usize = 34;
pub const SLOT_WORD_CHAL_START: usize = 57;
pub const SLOT_WORD_CHAL_LEN: usize = 3;
pub const SLOT_WORD_ZDIGEST_START: usize = 60;
pub const SLOT_WORD_ZDIGEST_LEN: usize = 5;
pub const SLOT_K_ACTIVE: usize = 65;

pub const DOMAIN_AFS: &[u8] = b"FLUXE-PQ-AFS-V1";
pub const DOMAIN_FS: &[u8] = b"FLUXE-PQ-FS-V1";
pub const DOMAIN_CHAL: &[u8] = b"FLUXE-PQ-CHAL-V1";
pub const DOMAIN_ZDIGEST: &[u8] = b"FLUXE-PQ-ZDIGEST-V1";
pub const DOMAIN_LINK: &[u8] = b"FLUXE-PQ-LINK-V1";

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CouplingError {
    InvalidLength,
    NonCanonicalFieldElement,
    NonZeroPadding,
    WordExceeds62Bits,
    InvalidTritEncoding,
    UnsupportedVersion,
    BatchSizeMismatch,
}

impl core::fmt::Display for CouplingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CouplingError {}

/// Canonical quadratic extension $\mathbb{F}_{p^2} = \mathbb{F}_p[V]/(V^2 - 2)$.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Fp64Ext2 {
    pub c0: u64,
    pub c1: u64,
}

impl Fp64Ext2 {
    pub const ZERO: Self = Self { c0: 0, c1: 0 };
    pub const ONE: Self = Self { c0: 1, c1: 0 };

    #[inline(always)]
    pub const fn new(c0: u64, c1: u64) -> Self {
        Self {
            c0: fp64_canonical(c0),
            c1: fp64_canonical(c1),
        }
    }

    #[inline(always)]
    pub const fn from_base(c0: u64) -> Self {
        Self {
            c0: fp64_canonical(c0),
            c1: 0,
        }
    }

    #[inline(always)]
    pub const fn as_pair(self) -> [u64; 2] {
        [self.c0, self.c1]
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        let [c0, c1] = fp64_ext2_add([self.c0, self.c1], [rhs.c0, rhs.c1]);
        Self { c0, c1 }
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        let [c0, c1] = fp64_ext2_sub([self.c0, self.c1], [rhs.c0, rhs.c1]);
        Self { c0, c1 }
    }

    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        let [c0, c1] = fp64_ext2_mul([self.c0, self.c1], [rhs.c0, rhs.c1]);
        Self { c0, c1 }
    }

    #[inline(always)]
    pub const fn mul_base(self, s: u64) -> Self {
        let s = fp64_canonical(s);
        Self {
            c0: crate::tables::fp64_mul(self.c0, s),
            c1: crate::tables::fp64_mul(self.c1, s),
        }
    }
}

/// Public inputs for a 2-in-2-out Fluxe PQ shielded spend (`168` canonical bytes).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct PublicInputs {
    pub merkle_root: [u8; 32],
    pub nullifier_0: [u8; 32],
    pub nullifier_1: [u8; 32],
    pub out_commitment_0: [u8; 32],
    pub out_commitment_1: [u8; 32],
    pub fee: u64,
}

pub const DUMMY_NOOP_PUB: PublicInputs = PublicInputs {
    merkle_root: [0u8; 32],
    nullifier_0: [
        0x71, 0x0e, 0x9b, 0x52, 0x3c, 0x84, 0x1a, 0x6f, 0xd0, 0x4b, 0x2e, 0x93, 0x58, 0xc7, 0x11,
        0x8a, 0x44, 0x29, 0xe6, 0x05, 0x7d, 0xb2, 0x39, 0xf1, 0x6c, 0x80, 0x54, 0xa3, 0x1e, 0x97,
        0x2b, 0x00,
    ],
    nullifier_1: [
        0x71, 0x0e, 0x9b, 0x52, 0x3c, 0x84, 0x1a, 0x6f, 0xd0, 0x4b, 0x2e, 0x93, 0x58, 0xc7, 0x11,
        0x8a, 0x44, 0x29, 0xe6, 0x05, 0x7d, 0xb2, 0x39, 0xf1, 0x6c, 0x80, 0x54, 0xa3, 0x1e, 0x97,
        0x2b, 0x01,
    ],
    out_commitment_0: [
        0x9a, 0x55, 0xc2, 0x18, 0x4e, 0x73, 0xb0, 0x2d, 0x61, 0x8f, 0x04, 0xd9, 0x37, 0x6e, 0xa2,
        0x5c, 0x88, 0x14, 0x3b, 0xf0, 0x69, 0xc5, 0x20, 0x7a, 0xe1, 0x48, 0x93, 0x0d, 0xb6, 0x52,
        0x7f, 0x00,
    ],
    out_commitment_1: [
        0x9a, 0x55, 0xc2, 0x18, 0x4e, 0x73, 0xb0, 0x2d, 0x61, 0x8f, 0x04, 0xd9, 0x37, 0x6e, 0xa2,
        0x5c, 0x88, 0x14, 0x3b, 0xf0, 0x69, 0xc5, 0x20, 0x7a, 0xe1, 0x48, 0x93, 0x0d, 0xb6, 0x52,
        0x7f, 0x01,
    ],
    fee: 0,
};

impl PublicInputs {
    pub fn to_bytes(&self) -> [u8; PUBLIC_INPUTS_BYTES] {
        let mut out = [0u8; PUBLIC_INPUTS_BYTES];
        out[0..32].copy_from_slice(&self.merkle_root);
        out[32..64].copy_from_slice(&self.nullifier_0);
        out[64..96].copy_from_slice(&self.nullifier_1);
        out[96..128].copy_from_slice(&self.out_commitment_0);
        out[128..160].copy_from_slice(&self.out_commitment_1);
        out[160..168].copy_from_slice(&self.fee.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CouplingError> {
        if bytes.len() != PUBLIC_INPUTS_BYTES {
            return Err(CouplingError::InvalidLength);
        }
        let mut merkle_root = [0u8; 32];
        let mut nullifier_0 = [0u8; 32];
        let mut nullifier_1 = [0u8; 32];
        let mut out_commitment_0 = [0u8; 32];
        let mut out_commitment_1 = [0u8; 32];
        merkle_root.copy_from_slice(&bytes[0..32]);
        nullifier_0.copy_from_slice(&bytes[32..64]);
        nullifier_1.copy_from_slice(&bytes[64..96]);
        out_commitment_0.copy_from_slice(&bytes[96..128]);
        out_commitment_1.copy_from_slice(&bytes[128..160]);
        let fee = u64::from_le_bytes(bytes[160..168].try_into().unwrap());
        Ok(Self {
            merkle_root,
            nullifier_0,
            nullifier_1,
            out_commitment_0,
            out_commitment_1,
            fee,
        })
    }
}

pub fn validate_h_lat_canonical(h_lat: &[u8; H_LAT_BYTES]) -> Result<[u64; H_LAT_COEFFS], CouplingError> {
    let mut out = [0u64; H_LAT_COEFFS];
    for i in 0..H_LAT_COEFFS {
        let v = u64::from_le_bytes(h_lat[i * 8..(i + 1) * 8].try_into().unwrap());
        if v >= FP64_MODULUS {
            return Err(CouplingError::NonCanonicalFieldElement);
        }
        out[i] = v;
    }
    Ok(out)
}

/// Exact Stage-2 `BLAKE3` Fiat-Shamir hash:
/// `h_fs_i = BLAKE3("FLUXE-PQ-FS-V1" || pub_i.to_bytes() || h_lat_i)`.
pub fn compute_fs_hash(pub_inputs: &PublicInputs, h_lat: &[u8; H_LAT_BYTES]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN_FS);
    hasher.update(&pub_inputs.to_bytes());
    hasher.update(h_lat);
    *hasher.finalize().as_bytes()
}

/// Exact `438`-byte preimage of `compute_fs_hash`.
pub fn fs_preimage(pub_inputs: &PublicInputs, h_lat: &[u8; H_LAT_BYTES]) -> [u8; 438] {
    let mut out = [0u8; 438];
    out[0..14].copy_from_slice(DOMAIN_FS);
    out[14..182].copy_from_slice(&pub_inputs.to_bytes());
    out[182..438].copy_from_slice(h_lat);
    out
}

/// Exact deterministic 24-weight sparse ternary challenge $c_i \in \{-1, 0, +1\}^{64}$
/// matching `pq-wire::derive_ternary_challenge`.
pub fn derive_ternary_challenge(h_fs: &[u8; 32]) -> [i8; CHALLENGE_TRITS] {
    let mut xof_bytes = [0u8; CHALLENGE_HAMMING_WEIGHT * 4 + 4];
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN_CHAL);
    hasher.update(h_fs);
    hasher.finalize_xof().fill(&mut xof_bytes);

    let mut indices = [0u8; CHALLENGE_TRITS];
    for i in 0..CHALLENGE_TRITS {
        indices[i] = i as u8;
    }

    for step in 0..CHALLENGE_HAMMING_WEIGHT {
        let r = u32::from_le_bytes(xof_bytes[step * 4..(step + 1) * 4].try_into().unwrap());
        let rem = (CHALLENGE_TRITS - step) as u64;
        let offset = (((r as u64) * rem) >> 32) as usize;
        let j = step + offset;
        indices.swap(step, j);
    }

    let sign_bits = u32::from_le_bytes(
        xof_bytes[CHALLENGE_HAMMING_WEIGHT * 4..CHALLENGE_HAMMING_WEIGHT * 4 + 4]
            .try_into()
            .unwrap(),
    );

    let mut c = [0i8; CHALLENGE_TRITS];
    for k in 0..CHALLENGE_HAMMING_WEIGHT {
        let pos = indices[k] as usize;
        let is_neg = ((sign_bits >> k) & 1) as i8;
        c[pos] = 1i8 - 2 * is_neg;
    }
    c
}

pub fn derive_fs_challenge(
    pub_inputs: &PublicInputs,
    h_lat: &[u8; H_LAT_BYTES],
) -> ([u8; 32], [i8; CHALLENGE_TRITS]) {
    let h_fs = compute_fs_hash(pub_inputs, h_lat);
    let c = derive_ternary_challenge(&h_fs);
    (h_fs, c)
}

pub fn pack_ternary_trits(c: &[i8; CHALLENGE_TRITS]) -> Result<[u8; CHALLENGE_BYTES], CouplingError> {
    let mut out = [0u8; CHALLENGE_BYTES];
    for (idx, &v) in c.iter().enumerate() {
        let code: u8 = match v {
            0 => 0b00,
            1 => 0b01,
            -1 => 0b10,
            _ => return Err(CouplingError::InvalidTritEncoding),
        };
        out[idx / 4] |= code << ((idx % 4) * 2);
    }
    Ok(out)
}

pub fn unpack_ternary_trits(bytes: &[u8; CHALLENGE_BYTES]) -> Result<[i8; CHALLENGE_TRITS], CouplingError> {
    let mut c = [0i8; CHALLENGE_TRITS];
    for idx in 0..CHALLENGE_TRITS {
        let code = (bytes[idx / 4] >> ((idx % 4) * 2)) & 0b11;
        c[idx] = match code {
            0b00 => 0,
            0b01 => 1,
            0b10 => -1,
            _ => return Err(CouplingError::InvalidTritEncoding),
        };
    }
    Ok(c)
}

pub fn pack_bytes_to_62bit_limbs(bytes: &[u8], out: &mut [u64]) -> Result<(), CouplingError> {
    let total_bits = bytes.len() * 8;
    let required_limbs = total_bits.div_ceil(W_LIMB_BITS);
    if out.len() != required_limbs {
        return Err(CouplingError::InvalidLength);
    }
    out.fill(0);
    for (bit_idx, limb) in out.iter_mut().enumerate() {
        let start_bit = bit_idx * W_LIMB_BITS;
        let end_bit = (start_bit + W_LIMB_BITS).min(total_bits);
        let mut acc = 0u64;
        for b in start_bit..end_bit {
            let byte = bytes[b / 8];
            let bit = ((byte >> (b % 8)) & 1) as u64;
            acc |= bit << (b - start_bit);
        }
        *limb = acc;
    }
    Ok(())
}

pub fn unpack_62bit_limbs_to_bytes(limbs: &[u64], out_bytes: &mut [u8]) -> Result<(), CouplingError> {
    let total_bits = out_bytes.len() * 8;
    let required_limbs = total_bits.div_ceil(W_LIMB_BITS);
    if limbs.len() != required_limbs {
        return Err(CouplingError::InvalidLength);
    }
    for &limb in limbs {
        if limb > W_LIMB_MASK {
            return Err(CouplingError::WordExceeds62Bits);
        }
    }
    out_bytes.fill(0);
    for (bit_idx, &limb) in limbs.iter().enumerate() {
        let start_bit = bit_idx * W_LIMB_BITS;
        let end_bit = (start_bit + W_LIMB_BITS).min(total_bits);
        let used_bits = end_bit - start_bit;
        if used_bits < W_LIMB_BITS && (limb >> used_bits) != 0 {
            return Err(CouplingError::NonZeroPadding);
        }
        for b in start_bit..end_bit {
            let bit = ((limb >> (b - start_bit)) & 1) as u8;
            out_bytes[b / 8] |= bit << (b % 8);
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SlotInput {
    pub slot_valid: bool,
    pub is_dummy_noop: bool,
    pub version: u8,
    pub pub_inputs: PublicInputs,
    #[serde(with = "serde_bytes_256")]
    pub h_lat: [u8; H_LAT_BYTES],
    #[serde(with = "serde_trits_64")]
    pub c_trits: [i8; CHALLENGE_TRITS],
    pub z_digest: [u8; Z_DIGEST_BYTES],
}

mod serde_bytes_256 {
    use super::H_LAT_BYTES;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &[u8; H_LAT_BYTES], ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_bytes(val)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<[u8; H_LAT_BYTES], D::Error> {
        let v: Vec<u8> = serde::Deserialize::deserialize(de)?;
        v.try_into()
            .map_err(|v: Vec<u8>| serde::de::Error::invalid_length(v.len(), &"256 bytes"))
    }
}

mod serde_trits_64 {
    use super::CHALLENGE_TRITS;
    use serde::{Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(val: &[i8; CHALLENGE_TRITS], ser: S) -> Result<S::Ok, S::Error> {
        val.as_slice().serialize(ser)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        de: D,
    ) -> Result<[i8; CHALLENGE_TRITS], D::Error> {
        let v: Vec<i8> = serde::Deserialize::deserialize(de)?;
        v.try_into()
            .map_err(|v: Vec<i8>| serde::de::Error::invalid_length(v.len(), &"64 i8 trits"))
    }
}

impl SlotInput {
    pub fn pack_words(&self) -> Result<[u64; WORDS_PER_SLOT], CouplingError> {
        if self.version != PROTOCOL_VERSION {
            return Err(CouplingError::UnsupportedVersion);
        }
        let _ = validate_h_lat_canonical(&self.h_lat)?;
        let c_bytes = pack_ternary_trits(&self.c_trits)?;

        let mut words = [0u64; WORDS_PER_SLOT];
        words[SLOT_WORD_HEADER] = (self.slot_valid as u64)
            | ((self.is_dummy_noop as u64) << 1)
            | ((self.version as u64) << 2);

        pack_bytes_to_62bit_limbs(
            &self.pub_inputs.to_bytes(),
            &mut words[SLOT_WORD_PUB_START..SLOT_WORD_PUB_START + SLOT_WORD_PUB_LEN],
        )?;
        pack_bytes_to_62bit_limbs(
            &self.h_lat,
            &mut words[SLOT_WORD_HLAT_START..SLOT_WORD_HLAT_START + SLOT_WORD_HLAT_LEN],
        )?;
        pack_bytes_to_62bit_limbs(
            &c_bytes,
            &mut words[SLOT_WORD_CHAL_START..SLOT_WORD_CHAL_START + SLOT_WORD_CHAL_LEN],
        )?;
        pack_bytes_to_62bit_limbs(
            &self.z_digest,
            &mut words[SLOT_WORD_ZDIGEST_START..SLOT_WORD_ZDIGEST_START + SLOT_WORD_ZDIGEST_LEN],
        )?;
        Ok(words)
    }

    pub fn unpack_words(words: &[u64; WORDS_PER_SLOT]) -> Result<Self, CouplingError> {
        for &w in words {
            if w > W_LIMB_MASK {
                return Err(CouplingError::WordExceeds62Bits);
            }
        }
        for &w in &words[SLOT_K_ACTIVE..WORDS_PER_SLOT] {
            if w != 0 {
                return Err(CouplingError::NonZeroPadding);
            }
        }
        let header = words[SLOT_WORD_HEADER];
        if (header >> 10) != 0 {
            return Err(CouplingError::NonZeroPadding);
        }
        let slot_valid = (header & 1) == 1;
        let is_dummy_noop = ((header >> 1) & 1) == 1;
        let version = ((header >> 2) & 0xFF) as u8;
        if version != PROTOCOL_VERSION {
            return Err(CouplingError::UnsupportedVersion);
        }

        let mut pub_bytes = [0u8; PUBLIC_INPUTS_BYTES];
        unpack_62bit_limbs_to_bytes(
            &words[SLOT_WORD_PUB_START..SLOT_WORD_PUB_START + SLOT_WORD_PUB_LEN],
            &mut pub_bytes,
        )?;
        let pub_inputs = PublicInputs::from_bytes(&pub_bytes)?;

        let mut h_lat = [0u8; H_LAT_BYTES];
        unpack_62bit_limbs_to_bytes(
            &words[SLOT_WORD_HLAT_START..SLOT_WORD_HLAT_START + SLOT_WORD_HLAT_LEN],
            &mut h_lat,
        )?;
        let _ = validate_h_lat_canonical(&h_lat)?;

        let mut c_bytes = [0u8; CHALLENGE_BYTES];
        unpack_62bit_limbs_to_bytes(
            &words[SLOT_WORD_CHAL_START..SLOT_WORD_CHAL_START + SLOT_WORD_CHAL_LEN],
            &mut c_bytes,
        )?;
        let c_trits = unpack_ternary_trits(&c_bytes)?;

        let mut z_digest = [0u8; Z_DIGEST_BYTES];
        unpack_62bit_limbs_to_bytes(
            &words[SLOT_WORD_ZDIGEST_START..SLOT_WORD_ZDIGEST_START + SLOT_WORD_ZDIGEST_LEN],
            &mut z_digest,
        )?;

        Ok(Self {
            slot_valid,
            is_dummy_noop,
            version,
            pub_inputs,
            h_lat,
            c_trits,
            z_digest,
        })
    }

    pub fn dummy_noop(h_lat: [u8; H_LAT_BYTES], z_digest: [u8; Z_DIGEST_BYTES]) -> Self {
        let (_, c_trits) = derive_fs_challenge(&DUMMY_NOOP_PUB, &h_lat);
        Self {
            slot_valid: true,
            is_dummy_noop: true,
            version: PROTOCOL_VERSION,
            pub_inputs: DUMMY_NOOP_PUB,
            h_lat,
            c_trits,
            z_digest,
        }
    }
}

/// Derives $\boldsymbol{\zeta}_1, \boldsymbol{\zeta}_2 \in (\mathbb{F}_{p^2})^{23}$
/// via `BLAKE3-XOF("FLUXE-PQ-LINK-V1" || transcript_seed)`.
pub fn derive_link_points(transcript_seed: &[u8]) -> ([Fp64Ext2; 23], [Fp64Ext2; 23]) {
    let mut xof = [0u8; 2 * 23 * 16];
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN_LINK);
    hasher.update(transcript_seed);
    hasher.finalize_xof().fill(&mut xof);

    let mut z1 = [Fp64Ext2::ZERO; 23];
    let mut z2 = [Fp64Ext2::ZERO; 23];
    for i in 0..23 {
        let off1 = i * 16;
        let c0 = fp64_from_u64(u64::from_le_bytes(xof[off1..off1 + 8].try_into().unwrap()));
        let c1 = fp64_from_u64(u64::from_le_bytes(
            xof[off1 + 8..off1 + 16].try_into().unwrap(),
        ));
        z1[i] = Fp64Ext2::new(c0, c1);

        let off2 = (23 + i) * 16;
        let d0 = fp64_from_u64(u64::from_le_bytes(xof[off2..off2 + 8].try_into().unwrap()));
        let d1 = fp64_from_u64(u64::from_le_bytes(
            xof[off2 + 8..off2 + 16].try_into().unwrap(),
        ));
        z2[i] = Fp64Ext2::new(d0, d1);
    }
    (z1, z2)
}

/// Precomputes `eq(point_word, k)` for `k in 0..128`.
pub fn eval_eq_word(point_word: &[Fp64Ext2; 7]) -> [Fp64Ext2; 128] {
    let mut eq_word = [Fp64Ext2::ONE; 128];
    for (bit, &r) in point_word.iter().enumerate() {
        let one_minus_r = Fp64Ext2::ONE.sub(r);
        let stride = 1usize << bit;
        for base in (0..128).step_by(stride * 2) {
            for j in 0..stride {
                let v = eq_word[base + j];
                eq_word[base + j] = v.mul(one_minus_r);
                eq_word[base + j + stride] = v.mul(r);
            }
        }
    }
    eq_word
}

/// Evaluates $\hat{W}_{\text{Flock}}(\boldsymbol{\zeta})$ natively via the factored
/// $K_{\text{active}} = 65$ slot-dot + $\log_2 N$-level slot folding tree.
pub fn eval_multilinear_w_factored(
    slots: &[[u64; WORDS_PER_SLOT]],
    point_word: &[Fp64Ext2; 7],
    point_slot: &[Fp64Ext2],
) -> Fp64Ext2 {
    assert_eq!(slots.len(), 1usize << point_slot.len());
    let eq_word = eval_eq_word(point_word);
    let mut slot_vals: Vec<Fp64Ext2> = slots
        .iter()
        .map(|slot| {
            let mut acc = Fp64Ext2::ZERO;
            for k in 0..SLOT_K_ACTIVE {
                if slot[k] != 0 {
                    acc = acc.add(eq_word[k].mul_base(slot[k]));
                }
            }
            acc
        })
        .collect();

    for &r in point_slot {
        let half = slot_vals.len() / 2;
        for j in 0..half {
            let a = slot_vals[2 * j];
            let b = slot_vals[2 * j + 1];
            slot_vals[j] = a.add(r.mul(b.sub(a)));
        }
        slot_vals.truncate(half);
    }
    slot_vals[0]
}

/// Dense multilinear evaluation matching `pq-wire::eval_multilinear_w`.
pub fn eval_multilinear_w(w: &[u64], point: &[Fp64Ext2]) -> Fp64Ext2 {
    let n_vars = point.len();
    assert_eq!(w.len(), 1usize << n_vars);
    let mut cur: Vec<Fp64Ext2> = w
        .iter()
        .map(|&v| Fp64Ext2::from_base(fp64_from_u64(v)))
        .collect();
    for &r in point {
        let half = cur.len() / 2;
        for j in 0..half {
            let a = cur[2 * j];
            let b = cur[2 * j + 1];
            cur[j] = a.add(r.mul(b.sub(a)));
        }
        cur.truncate(half);
    }
    cur[0]
}

/// Boundary transcript between Stage-A (`Akita fp64_dense_recursive`) and Stage-B
/// (`flock-pq-agg`).
///
/// Once Milestone 2 finalizes `StageAProof` (`fluxe_fp64_n65536.aks`), its verifier
/// claims & serialized proof bytes deserialize directly into `StageATranscriptInput`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AkitaTraceStep {
    /// Keccak Spongefish duplex permutation input XOR delta (rate = 17 u64 words = 136 bytes)
    /// and resulting state before/after absorption, plus verifier field operations replayed
    /// inside Stage-B.
    pub absorb_words: [u64; 17],
    pub mul_pairs: Vec<(u64, u64)>,
    pub add_pairs: Vec<(u64, u64, bool)>, // (a, b, is_sub)
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StageATranscriptInput {
    /// Batch size `N` (must be power of two, `N = 65_536` for production `L = 1`).
    pub num_slots: usize,
    /// `transcript_seed` feeding `"FLUXE-PQ-LINK-V1"`.
    pub transcript_seed: [u8; 32],
    /// Stage-A Setup-Commitment root / public digest (`y_setup` binding `fluxe_fp64_n65536.aks`).
    pub setup_commitment_digest: [u64; 4],
    /// Stage-A claimed evaluations $y_1 = \hat{W}(\boldsymbol{\zeta}_1)$, $y_2 = \hat{W}(\boldsymbol{\zeta}_2)$ in $\mathbb{F}_{p^2}$.
    pub y1: Fp64Ext2,
    pub y2: Fp64Ext2,
    /// Ordered Akita verifier Keccak Spongefish + field operations (`fp64_dense_recursive`):
    /// setup contribution, Stage 1/2/3 sumchecks, ring-switch, coefficient packing,
    /// fold root/suffix/terminal, and terminal direct checks.
    pub akita_steps: Vec<AkitaTraceStep>,
    /// Public Akita final claim checked equal to the replayed Keccak / field terminal value.
    pub akita_terminal_claim: [u64; 2],
}

impl StageATranscriptInput {
    /// Computes deterministic synthetic/golden Stage-A transcript matching `slots`
    /// and `akita_fp64_dense_recursive` Keccak Spongefish & field workload profile.
    pub fn build_synthetic(
        slots: &[SlotInput],
        transcript_seed: [u8; 32],
        setup_commitment_digest: [u64; 4],
        num_keccak_rounds: usize,
    ) -> Result<Self, CouplingError> {
        let n = slots.len();
        if !n.is_power_of_two() || n == 0 {
            return Err(CouplingError::BatchSizeMismatch);
        }
        let log_n = n.trailing_zeros() as usize;
        let packed_slots: Vec<[u64; WORDS_PER_SLOT]> = slots
            .iter()
            .map(SlotInput::pack_words)
            .collect::<Result<Vec<_>, _>>()?;

        let (z1, z2) = derive_link_points(&transcript_seed);
        let y1 = eval_multilinear_w_factored(&packed_slots, &z1[0..7].try_into().unwrap(), &z1[7..7 + log_n]);
        let y2 = eval_multilinear_w_factored(&packed_slots, &z2[0..7].try_into().unwrap(), &z2[7..7 + log_n]);

        // Replay deterministic Keccak Spongefish transcript binding setup_digest, y1, y2, and batch commitment.
        let mut keccak_state = [0u64; 25];
        let mut steps = Vec::with_capacity(num_keccak_rounds.max(1));
        let mut acc = Fp64Ext2::ONE;

        // First sponge block commits to setup_digest, y1, y2, transcript_seed
        let mut first_absorb = [0u64; 17];
        first_absorb[0..4].copy_from_slice(&setup_commitment_digest);
        first_absorb[4] = y1.c0;
        first_absorb[5] = y1.c1;
        first_absorb[6] = y2.c0;
        first_absorb[7] = y2.c1;
        for j in 0..4 {
            first_absorb[8 + j] = u64::from_le_bytes(transcript_seed[j * 8..(j + 1) * 8].try_into().unwrap());
        }
        first_absorb[12] = n as u64;
        first_absorb[13] = 0x01; // domain sep pad

        for round_idx in 0..num_keccak_rounds.max(1) {
            let mut absorb = if round_idx == 0 {
                first_absorb
            } else {
                let mut a = [0u64; 17];
                a[0] = keccak_state[0] ^ acc.c0 ^ (round_idx as u64);
                a[1] = keccak_state[1] ^ acc.c1;
                a[16] = 0x8000_0000_0000_0001;
                a
            };
            for i in 0..17 {
                keccak_state[i] ^= absorb[i];
            }
            crate::tables::keccak_f1600_native(&mut keccak_state);

            // Simulate verifier Stage 1/2/3/fold Fp64 linear/mul checks bound to squeezed challenges
            let r = Fp64Ext2::new(
                fp64_from_u64(keccak_state[0]),
                fp64_from_u64(keccak_state[1]),
            );
            let mut mul_pairs = Vec::with_capacity(8);
            let mut add_pairs = Vec::with_capacity(4);
            // Chain acc = acc * r + sumcheck_round_term
            let p0 = crate::tables::fp64_mul(acc.c0, r.c0);
            let p1 = crate::tables::fp64_mul(acc.c1, r.c1);
            let p2 = crate::tables::fp64_mul(p1, 2);
            let c0 = fp64_add(p0, p2);
            let p3 = crate::tables::fp64_mul(acc.c0, r.c1);
            let p4 = crate::tables::fp64_mul(acc.c1, r.c0);
            let c1 = fp64_add(p3, p4);
            mul_pairs.push((acc.c0, r.c0));
            mul_pairs.push((acc.c1, r.c1));
            mul_pairs.push((p1, 2));
            mul_pairs.push((acc.c0, r.c1));
            mul_pairs.push((acc.c1, r.c0));
            add_pairs.push((p0, p2, false));
            add_pairs.push((p3, p4, false));
            acc = Fp64Ext2::new(c0, c1).add(Fp64Ext2::new(
                fp64_from_u64(keccak_state[2]),
                fp64_from_u64(keccak_state[3]),
            ));
            let _ = absorb[0];
            absorb[0] ^= 0; // keep absorb exact

            steps.push(AkitaTraceStep {
                absorb_words: absorb,
                mul_pairs,
                add_pairs,
            });
        }

        let last_step = steps.last().unwrap();
        let last_mul = last_step.mul_pairs.last().unwrap();
        let last_mul_val = crate::tables::fp64_mul(last_mul.0, last_mul.1);
        let last_add = last_step.add_pairs.last().unwrap();
        let last_add_val = if last_add.2 {
            crate::tables::fp64_sub(last_add.0, last_add.1)
        } else {
            fp64_add(last_add.0, last_add.1)
        };
        let akita_terminal_claim = [
            keccak_state[0] ^ last_mul_val,
            keccak_state[1] ^ last_add_val,
        ];

        Ok(Self {
            num_slots: n,
            transcript_seed,
            setup_commitment_digest,
            y1,
            y2,
            akita_steps: steps,
            akita_terminal_claim,
        })
    }
}

/// Deterministic PRNG helper for tests & synthetic batches (SplitMix64).
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Generates `n` valid `SlotInput` records with deterministic synthetic `pub_inputs`,
/// canonical `h_lat`, valid 2-stage `BLAKE3` FS `c_trits`, and `z_digest`.
pub fn make_synthetic_slots(n: usize, seed: u64) -> Vec<SlotInput> {
    let mut rng = seed;
    (0..n)
        .map(|i| {
            let mut pub_inputs = DUMMY_NOOP_PUB;
            let tag = splitmix64(&mut rng);
            pub_inputs.fee = (i as u64) * 1000 + (tag & 0xFFFF);
            pub_inputs.merkle_root[0..8].copy_from_slice(&tag.to_le_bytes());

            let mut h_lat = [0u8; H_LAT_BYTES];
            for k in 0..H_LAT_COEFFS {
                let v = fp64_from_u64(splitmix64(&mut rng));
                h_lat[k * 8..(k + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            let (_, c_trits) = derive_fs_challenge(&pub_inputs, &h_lat);
            let mut z_digest = [0u8; Z_DIGEST_BYTES];
            for chunk in 0..4 {
                z_digest[chunk * 8..(chunk + 1) * 8]
                    .copy_from_slice(&splitmix64(&mut rng).to_le_bytes());
            }
            SlotInput {
                slot_valid: true,
                is_dummy_noop: false,
                version: PROTOCOL_VERSION,
                pub_inputs,
                h_lat,
                c_trits,
                z_digest,
            }
        })
        .collect()
}
