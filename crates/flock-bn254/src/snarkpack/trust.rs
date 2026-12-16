//! Caller-pinned original VK and validated complete group-only SRS.
use super::{
    native, transcript,
    wire::{self, G1, G2, Result, Scalar},
};
use ark04_bn254::Bn254;
use ark04_ec::CurveGroup;
use snarkpack_native::srs::{GenericSRS, ProverSRS, VerifierSRS};

// Count actual whole-validation attempts on the calling test thread only.
#[cfg(test)]
std::thread_local! {
    static WHOLE_VALIDATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub struct TrustedBundle {
    n: usize,
    capacity: usize,
    digest: [u8; 32],
    key_record: Vec<u64>,
    trust_record: Vec<u64>,
    pub(crate) vk: ark04_groth16::VerifyingKey<Bn254>,
    pub(crate) prover: ProverSRS<Bn254>,
    pub(crate) verifier: VerifierSRS<Bn254>,
}
pub fn srs_record(srs: &GenericSRS<Bn254>, capacity: usize) -> Result<Vec<u64>> {
    wire::batch(capacity)?;
    if [
        srs.g_alpha_powers.len(),
        srs.h_alpha_powers.len(),
        srs.g_beta_powers.len(),
        srs.h_beta_powers.len(),
    ] != [2 * capacity; 4]
    {
        return Err("whole SRS lengths");
    }
    #[cfg(test)]
    WHOLE_VALIDATIONS.with(|count| count.set(count.get() + 1));
    srs.validate().map_err(|_| "invalid whole SRS")?;
    let ga = srs
        .g_alpha_powers
        .iter()
        .map(|&p| native::from_g1(p).map(|p| p.encode()))
        .collect::<Result<Vec<_>>>()?;
    let ha = srs
        .h_alpha_powers
        .iter()
        .map(|&p| native::from_g2(p).map(|p| p.encode()))
        .collect::<Result<Vec<_>>>()?;
    let gb = srs
        .g_beta_powers
        .iter()
        .map(|&p| native::from_g1(p).map(|p| p.encode()))
        .collect::<Result<Vec<_>>>()?;
    let hb = srs
        .h_beta_powers
        .iter()
        .map(|&p| native::from_g2(p).map(|p| p.encode()))
        .collect::<Result<Vec<_>>>()?;
    let r = wire::record(
        16,
        &[
            wire::label(b"BN254"),
            wire::record(15, &crate::BASE_MODULUS),
            wire::record(15, &crate::SCALAR_MODULUS),
            wire::record(1, &[capacity as u64]),
            wire::sequence(&ga),
            wire::sequence(&ha),
            wire::sequence(&gb),
            wire::sequence(&hb),
        ]
        .concat(),
    );
    if r.len() * 8 != 264 + 960 * capacity {
        return Err("SRS record size");
    }
    Ok(r)
}
pub fn srs_digest(srs: &GenericSRS<Bn254>, capacity: usize) -> Result<[u8; 32]> {
    Ok(transcript::hash32(b"srs", &[srs_record(srs, capacity)?]))
}
/// Strict complete R16 reader. Count and digest come from the caller.
pub fn decode_srs(input: &[u8], capacity: usize, pin: [u8; 32]) -> Result<GenericSRS<Bn254>> {
    wire::batch(capacity)?;
    if input.len() != 264 + 960 * capacity {
        return Err("SRS byte size");
    }
    let words = wire::words(input)?;
    let mut outer = wire::Reader::new(&words);
    let mut r = wire::Reader::new(outer.take(16)?);
    outer.end()?;
    if r.take(8)? != &wire::label(b"BN254")[2..]
        || r.take(15)? != crate::BASE_MODULUS
        || r.take(15)? != crate::SCALAR_MODULUS
        || r.scalar_u64()? != capacity as u64
    {
        return Err("SRS identifiers");
    }
    let read_g1 = |r: &mut wire::Reader<'_>| -> Result<Vec<ark04_bn254::G1Affine>> {
        let mut seq = wire::Reader::new(r.take(9)?);
        if seq.raw()? != 2 * capacity as u64 {
            return Err("SRS G1 count");
        }
        let out = (0..2 * capacity)
            .map(|_| G1::read(&mut seq).map(native::g1))
            .collect::<Result<Vec<_>>>()?;
        seq.end()?;
        Ok(out)
    };
    let read_g2 = |r: &mut wire::Reader<'_>| -> Result<Vec<ark04_bn254::G2Affine>> {
        let mut seq = wire::Reader::new(r.take(9)?);
        if seq.raw()? != 2 * capacity as u64 {
            return Err("SRS G2 count");
        }
        let out = (0..2 * capacity)
            .map(|_| G2::read(&mut seq).map(native::g2))
            .collect::<Result<Vec<_>>>()?;
        seq.end()?;
        Ok(out)
    };
    let out = GenericSRS {
        g_alpha_powers: read_g1(&mut r)?,
        h_alpha_powers: read_g2(&mut r)?,
        g_beta_powers: read_g1(&mut r)?,
        h_beta_powers: read_g2(&mut r)?,
    };
    r.end()?;
    let record = srs_record(&out, capacity)?;
    if transcript::hash32(b"srs", std::slice::from_ref(&record)) != pin
        || wire::bytes(&record) != input
    {
        return Err("SRS caller pin/canonicality");
    }
    Ok(out)
}
impl TrustedBundle {
    pub fn new(
        key: &crate::groth16::VerificationKey,
        srs: &GenericSRS<Bn254>,
        capacity: usize,
        n: usize,
        pinned_digest: [u8; 32],
    ) -> Result<Self> {
        wire::batch(n)?;
        if n > capacity {
            return Err("batch exceeds SRS");
        }
        let digest = srs_digest(srs, capacity)?;
        if digest != pinned_digest {
            return Err("caller SRS digest mismatch");
        }
        let vk = native::vk(key)?;
        let l = key.k.len() - 1;
        let mut key_fields = vec![
            wire::record(1, &[l as u64]),
            G1::from_value(key.alpha)?.encode(),
            G2::from_value(key.beta)?.encode(),
            G2::from_value(key.gamma)?.encode(),
            G2::from_value(key.delta)?.encode(),
        ];
        for &p in &key.k {
            key_fields.push(G1::from_value(p)?.encode());
        }
        let key_record = wire::record(10, &key_fields.concat());
        let (prover, verifier) = srs.specialize(n);
        let trust_record = wire::record(
            11,
            &[
                wire::record(1, &[capacity as u64]),
                wire::record(1, &[n as u64]),
                wire::record(7, &wire::words(&digest)?),
                native::from_g1(verifier.g.into_affine())?.encode(),
                native::from_g2(verifier.h.into_affine())?.encode(),
                native::from_g1(verifier.g_alpha.into_affine())?.encode(),
                native::from_g1(verifier.g_beta.into_affine())?.encode(),
                native::from_g2(verifier.h_alpha.into_affine())?.encode(),
                native::from_g2(verifier.h_beta.into_affine())?.encode(),
            ]
            .concat(),
        );
        Ok(Self {
            n,
            capacity,
            digest,
            key_record,
            trust_record,
            vk,
            prover,
            verifier,
        })
    }
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn l(&self) -> usize {
        self.vk.gamma_abc_g1.len() - 1
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
    pub fn publics(&self, words: &[u64]) -> Result<Vec<Scalar>> {
        let expected = self
            .n
            .checked_mul(self.l())
            .and_then(|x| x.checked_add(0))
            .and_then(|x| x.checked_mul(4))
            .ok_or("public word count overflow")?;
        if words.len() != expected {
            return Err("public word count");
        }
        words
            .chunks_exact(4)
            .map(|p| Scalar::new(p.try_into().unwrap()))
            .collect()
    }
    fn statement_expected_bytes(&self) -> Result<usize> {
        let l = self.l();
        1584usize
            .checked_add(
                88usize
                    .checked_mul(l + 1)
                    .ok_or("statement size overflow")?,
            )
            .and_then(|x| x.checked_add(48usize.checked_mul(self.n)?.checked_mul(l)?))
            .ok_or("statement size overflow")
    }
    pub fn statement(&self, words: &[u64]) -> Result<Vec<u64>> {
        let values = self.publics(words)?;
        let expected_bytes = self.statement_expected_bytes()?;
        let label_bn254 = wire::label(b"BN254");
        let base_mod = wire::record(15, &crate::BASE_MODULUS);
        let scalar_mod = wire::record(15, &crate::SCALAR_MODULUS);
        let seq_payload_len = 1 + 6 * values.len();
        let stmt_payload_len = label_bn254.len()
            + base_mod.len()
            + scalar_mod.len()
            + self.key_record.len()
            + self.trust_record.len()
            + 2
            + seq_payload_len;
        let stmt_len = 2 + stmt_payload_len;
        if stmt_len * 8 != expected_bytes {
            return Err("statement size");
        }
        let mut out = Vec::with_capacity(stmt_len);
        out.push(12);
        out.push(stmt_payload_len as u64);
        out.extend_from_slice(&label_bn254);
        out.extend_from_slice(&base_mod);
        out.extend_from_slice(&scalar_mod);
        out.extend_from_slice(&self.key_record);
        out.extend_from_slice(&self.trust_record);
        out.push(9);
        out.push(seq_payload_len as u64);
        out.push(values.len() as u64);
        for v in values {
            out.push(2);
            out.push(4);
            out.extend_from_slice(&v.words());
        }
        debug_assert_eq!(out.len(), stmt_len);
        Ok(out)
    }
    /// Streams `transcript::hash32(b"hcom", &[self.statement(words)?])` directly into
    /// BLAKE3 without intermediate `Vec<u64>` allocations or byte-vector copies.
    pub(crate) fn hcom_hash(&self, words: &[u64]) -> Result<[u8; 32]> {
        let num_scalars = self
            .n
            .checked_mul(self.l())
            .ok_or("public word count overflow")?;
        let expected_words = num_scalars
            .checked_mul(4)
            .ok_or("public word count overflow")?;
        if words.len() != expected_words {
            return Err("public word count");
        }
        let expected_bytes = self.statement_expected_bytes()?;
        let label_bn254 = wire::label(b"BN254");
        let base_mod = wire::record(15, &crate::BASE_MODULUS);
        let scalar_mod = wire::record(15, &crate::SCALAR_MODULUS);
        let seq_payload_len = 1 + 6 * num_scalars;
        let stmt_payload_len = label_bn254.len()
            + base_mod.len()
            + scalar_mod.len()
            + self.key_record.len()
            + self.trust_record.len()
            + 2
            + seq_payload_len;
        let stmt_len = 2 + stmt_payload_len;
        if stmt_len * 8 != expected_bytes {
            return Err("statement size");
        }

        let mut hasher = blake3::Hasher::new();
        let mut buf = [0u8; 4096];
        let mut pos = 0usize;
        let flush = |hasher: &mut blake3::Hasher, buf: &[u8; 4096], pos: &mut usize| {
            if *pos > 0 {
                hasher.update(&buf[..*pos]);
                *pos = 0;
            }
        };
        let mut push_words = |ws: &[u64]| {
            for &w in ws {
                if pos + 8 > buf.len() {
                    flush(&mut hasher, &buf, &mut pos);
                }
                buf[pos..pos + 8].copy_from_slice(&w.to_le_bytes());
                pos += 8;
            }
        };

        // transcript::preimage(b"hcom", &[stmt])
        push_words(&wire::label(b"flock-bn254-snarkpack"));
        push_words(&wire::label(b"hcom"));
        // wire::sequence(&[stmt]) header: [9, 1 + stmt_len, 1]
        push_words(&[9, (1 + stmt_len) as u64, 1]);
        // stmt = wire::record(12, ...)
        push_words(&[12, stmt_payload_len as u64]);
        push_words(&label_bn254);
        push_words(&base_mod);
        push_words(&scalar_mod);
        push_words(&self.key_record);
        push_words(&self.trust_record);
        // wire::sequence(scalars) header
        push_words(&[9, seq_payload_len as u64, num_scalars as u64]);
        for chunk in words.chunks_exact(4) {
            let s = Scalar::new([chunk[0], chunk[1], chunk[2], chunk[3]])?;
            let sw = s.words();
            push_words(&[2, 4, sw[0], sw[1], sw[2], sw[3]]);
        }
        flush(&mut hasher, &buf, &mut pos);
        Ok(*hasher.finalize().as_bytes())
    }
}

#[cfg(test)]
mod prep_tests {
    use super::*;
    use ark04_ec::AffineRepr;
    use ark04_ff::PrimeField;
    use rand08::SeedableRng;

    const CAPACITY: usize = 16;

    // Same ordinary fixture/seed as snarkpack_srs_validation; remote execution only.
    fn fixture() -> GenericSRS<Bn254> {
        snarkpack_native::srs::setup_fake_srs::<Bn254, _>(
            &mut rand08::rngs::StdRng::seed_from_u64(0x535253), CAPACITY,
        )
    }

    fn key() -> crate::groth16::VerificationKey {
        use ark_bn254::{Fq, Fq2, G1Affine, G2Affine};
        use std::str::FromStr;
        let j: serde_json::Value =
            serde_json::from_str(include_str!("../../testdata/ordinary-1.json")).unwrap();
        let f = |v: &serde_json::Value| Fq::from_str(v.as_str().unwrap()).unwrap();
        let g = |v: &serde_json::Value| G1Affine::new_unchecked(f(&v[0]), f(&v[1]));
        let h = |v: &serde_json::Value| G2Affine::new_unchecked(
            Fq2::new(f(&v[0]), f(&v[1])), Fq2::new(f(&v[2]), f(&v[3])),
        );
        crate::groth16::VerificationKey {
            alpha: g(&j["alpha"]), beta: h(&j["beta"]),
            gamma: h(&j["gamma"]), delta: h(&j["delta"]),
            k: vec![g(&j["K"][0]), g(&j["K"][1])],
        }
    }

    // Frozen R16 encoder without validation: independent byte oracle and a way to
    // pin intentionally invalid points/powers without asking production to accept them.
    fn raw_record(s: &GenericSRS<Bn254>) -> Vec<u64> {
        let g = |p: &ark04_bn254::G1Affine| {
            let mut words = vec![u64::from(p.infinity)];
            if p.infinity { words.resize(9, 0); }
            else { words.extend(p.x.into_bigint().0); words.extend(p.y.into_bigint().0); }
            wire::record(4, &words)
        };
        let h = |p: &ark04_bn254::G2Affine| {
            let mut words = vec![u64::from(p.infinity)];
            if p.infinity { words.resize(17, 0); }
            else {
                for c in [p.x.c0, p.x.c1, p.y.c0, p.y.c1] { words.extend(c.into_bigint().0); }
            }
            wire::record(5, &words)
        };
        wire::record(16, &[
            wire::label(b"BN254"), wire::record(15, &crate::BASE_MODULUS),
            wire::record(15, &crate::SCALAR_MODULUS), wire::record(1, &[CAPACITY as u64]),
            wire::sequence(&s.g_alpha_powers.iter().map(g).collect::<Vec<_>>()),
            wire::sequence(&s.h_alpha_powers.iter().map(h).collect::<Vec<_>>()),
            wire::sequence(&s.g_beta_powers.iter().map(g).collect::<Vec<_>>()),
            wire::sequence(&s.h_beta_powers.iter().map(h).collect::<Vec<_>>()),
        ].concat())
    }

    fn counted<T>(f: impl FnOnce() -> T) -> (T, usize) {
        WHOLE_VALIDATIONS.with(|c| c.set(0));
        let result = f();
        (result, WHOLE_VALIDATIONS.with(|c| c.get()))
    }

    #[test]
    fn accepted_decode_validates_exactly_one_record() {
        let s = fixture();
        let record = raw_record(&s);
        let bytes = wire::bytes(&record);
        let pin = transcript::hash32(b"srs", &[record.clone()]);
        // Existing frozen fixture pin, not regenerated from the implementation.
        assert_eq!(pin, [
            0x8c, 0x93, 0x19, 0x15, 0x7b, 0x95, 0xda, 0xb7,
            0x92, 0x6a, 0x7f, 0xca, 0x8d, 0x57, 0xb5, 0xf2,
            0x19, 0xbf, 0x75, 0x72, 0x15, 0x20, 0x48, 0xb2,
            0x68, 0xd2, 0x43, 0x81, 0x2f, 0x70, 0x9d, 0xf2,
        ]);
        assert_eq!(srs_record(&s, CAPACITY).unwrap(), record);
        assert_eq!(bytes.len(), 264 + 960 * CAPACITY);
        let (decoded, count) = counted(|| decode_srs(&bytes, CAPACITY, pin));
        let decoded = decoded.unwrap();
        assert_eq!(decoded, s);
        assert_eq!(wire::bytes(&raw_record(&decoded)), bytes);
        assert_eq!(transcript::hash32(b"srs", &[raw_record(&decoded)]), pin);
        assert_eq!(count, 1, "accepted decode repeats whole SRS validation");
    }

    #[test]
    fn public_entry_points_validate_independently_on_every_call() {
        let s = fixture();
        let key = key();
        let record = raw_record(&s);
        let pin = transcript::hash32(b"srs", &[record.clone()]);
        for _ in 0..2 {
            let (r, count) = counted(|| srs_record(&s, CAPACITY));
            assert_eq!(r.unwrap(), record);
            assert_eq!(count, 1);
            let (d, count) = counted(|| srs_digest(&s, CAPACITY));
            assert_eq!(d.unwrap(), pin);
            assert_eq!(count, 1);
            let (bundle, count) = counted(|| TrustedBundle::new(&key, &s, CAPACITY, 2, pin));
            let bundle = bundle.unwrap();
            assert_eq!(bundle.capacity(), CAPACITY);
            assert_eq!(bundle.digest(), pin);
            assert_eq!(count, 1);
        }
        let mut bad = s.clone();
        let last = bad.h_beta_powers.len() - 1;
        bad.h_beta_powers[last] = bad.h_beta_powers[last - 1];
        for _ in 0..2 {
            let (r, count) = counted(|| srs_record(&bad, CAPACITY));
            assert_eq!(r.unwrap_err(), "invalid whole SRS");
            assert_eq!(count, 1);
            let (r, count) = counted(|| srs_digest(&bad, CAPACITY));
            assert_eq!(r.unwrap_err(), "invalid whole SRS");
            assert_eq!(count, 1);
            let (r, count) = counted(|| TrustedBundle::new(&key, &bad, CAPACITY, 2, pin));
            assert!(matches!(r, Err("invalid whole SRS")));
            assert_eq!(count, 1);
        }
    }

    #[test]
    fn decode_rejects_pin_length_capacity_and_noncanonical_bytes() {
        let s = fixture();
        let record = raw_record(&s);
        let bytes = wire::bytes(&record);
        let pin = transcript::hash32(b"srs", &[record.clone()]);
        let mut wrong = pin;
        wrong[0] ^= 1;
        assert_eq!(decode_srs(&bytes, CAPACITY, wrong).unwrap_err(), "SRS caller pin/canonicality");
        for capacity in [0, 1, 3, 8, 32, 65537, 131072] {
            assert!(decode_srs(&bytes, capacity, pin).is_err());
        }
        for len in [0, 1, bytes.len() - 8, bytes.len() - 1] {
            assert!(decode_srs(&bytes[..len], CAPACITY, pin).is_err());
        }
        let mut trailing = bytes.clone();
        trailing.extend([0; 8]);
        assert!(decode_srs(&trailing, CAPACITY, pin).is_err());
        // Outer tag/length, declared capacity, sequence count, noncanonical Fq,
        // and inconsistent infinity flag. Re-pin each mutation to isolate parsing.
        for case in 0..6 {
            let mut words = record.clone();
            let last = words.len() - 19;
            match case {
                0 => words[0] = 15,
                1 => words[1] -= 1,
                2 => words[20] = 8,
                3 => words[23] -= 1,
                4 => words[last + 3..last + 7].copy_from_slice(&crate::BASE_MODULUS),
                5 => words[last + 2] = 1,
                _ => unreachable!(),
            }
            let pin = transcript::hash32(b"srs", &[words.clone()]);
            assert!(decode_srs(&wire::bytes(&words), CAPACITY, pin).is_err(), "case={case}");
        }
        let mut short = s.clone();
        short.h_beta_powers.pop();
        assert_eq!(srs_record(&short, CAPACITY).unwrap_err(), "whole SRS lengths");
        assert!(srs_digest(&short, CAPACITY).is_err());
        assert!(TrustedBundle::new(&key(), &short, CAPACITY, 2, pin).is_err());
    }

    #[test]
    fn decode_rejects_late_invalid_points_powers_infinity_and_subgroup() {
        use ark04_bn254::{Fq, Fq2, G1Affine, G2Affine};
        let s = fixture();
        let last = 2 * CAPACITY - 1;
        let torsion = (0..100u64).find_map(|i| {
            G2Affine::get_point_from_x_unchecked(Fq2::new(i.into(), 1u64.into()), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        }).expect("existing bounded non-subgroup fixture recipe");
        assert!(torsion.is_on_curve());
        assert!(!torsion.is_in_correct_subgroup_assuming_on_curve());
        for group in 0..4 {
            for kind in 0..(if group < 2 { 3 } else { 4 }) {
                let mut bad = s.clone();
                if group < 2 {
                    let v = if group == 0 { &mut bad.g_alpha_powers } else { &mut bad.g_beta_powers };
                    v[last] = match kind {
                        0 => v[last - 1],
                        1 => G1Affine::zero(),
                        _ => G1Affine::new_unchecked(Fq::from(1u64), Fq::from(1u64)),
                    };
                } else {
                    let v = if group == 2 { &mut bad.h_alpha_powers } else { &mut bad.h_beta_powers };
                    v[last] = match kind {
                        0 => v[last - 1],
                        1 => G2Affine::zero(),
                        2 => G2Affine::new_unchecked(Fq2::from(1u64), Fq2::from(1u64)),
                        _ => torsion,
                    };
                }
                let record = raw_record(&bad);
                let pin = transcript::hash32(b"srs", &[record.clone()]);
                let (result, count) = counted(|| decode_srs(&wire::bytes(&record), CAPACITY, pin));
                assert!(result.is_err(), "group={group} kind={kind}");
                if kind <= 1 {
                    assert_eq!(result.unwrap_err(), "invalid whole SRS");
                    assert_eq!(count, 1, "late power/infinity must reach whole validation");
                }
                assert!(srs_record(&bad, CAPACITY).is_err());
                assert!(srs_digest(&bad, CAPACITY).is_err());
                assert!(TrustedBundle::new(&key(), &bad, CAPACITY, 2, pin).is_err());
            }
        }
    }

    #[test]
    fn streaming_hcom_hash_matches_materialized_statement_for_all_l() {
        let s = fixture();
        let pin = srs_digest(&s, CAPACITY).unwrap();
        let base_key = key();
        let g1_gen = base_key.k[0];
        for l in [0usize, 1, 3, 5] {
            let mut k = base_key.clone();
            k.k = vec![g1_gen; l + 1];
            let n = 4usize;
            let bundle = TrustedBundle::new(&k, &s, CAPACITY, n, pin).unwrap();
            let publics: Vec<u64> = (0..n * l)
                .flat_map(|i| [(i as u64) * 17 + 3, i as u64, 0, 0])
                .collect();
            let expected = transcript::hash32(b"hcom", &[bundle.statement(&publics).unwrap()]);
            assert_eq!(bundle.hcom_hash(&publics).unwrap(), expected, "l={l}");
            if l > 0 {
                let mut bad = publics.clone();
                bad[0..4].copy_from_slice(&crate::SCALAR_MODULUS);
                assert_eq!(bundle.hcom_hash(&bad).unwrap_err(), "noncanonical Fr");
                assert_eq!(bundle.statement(&bad).unwrap_err(), "noncanonical Fr");
            }
        }
    }
}
