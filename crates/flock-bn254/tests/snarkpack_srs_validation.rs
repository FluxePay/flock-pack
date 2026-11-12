use ark04_bn254::Bn254;
use flock_bn254::snarkpack::{trust, wire};
use rand08::SeedableRng;

#[test]
fn deterministic_r16_and_pin_across_pools() {
    for n in [16, 64] {
        let s = snarkpack_native::srs::setup_fake_srs::<Bn254, _>(
            &mut rand08::rngs::StdRng::seed_from_u64(0x535253),
            n,
        );
        let before = wire::bytes(&trust::srs_record(&s, n).unwrap());
        let pin = trust::srs_digest(&s, n).unwrap();
        let expected_pin: [u8; 32] = match n {
            16 => [
                0x8c, 0x93, 0x19, 0x15, 0x7b, 0x95, 0xda, 0xb7, 0x92, 0x6a, 0x7f, 0xca, 0x8d, 0x57,
                0xb5, 0xf2, 0x19, 0xbf, 0x75, 0x72, 0x15, 0x20, 0x48, 0xb2, 0x68, 0xd2, 0x43, 0x81,
                0x2f, 0x70, 0x9d, 0xf2,
            ],
            64 => [
                0xc9, 0xd5, 0x48, 0x41, 0x05, 0x90, 0x8b, 0x87, 0xa8, 0xc9, 0xe6, 0x46, 0x72, 0xc0,
                0x01, 0x80, 0xd7, 0x3f, 0x28, 0xff, 0x79, 0x9b, 0xfb, 0x3d, 0x5a, 0x68, 0x6e, 0xc7,
                0x49, 0xb5, 0xc4, 0xaf,
            ],
            _ => unreachable!(),
        };
        assert_eq!(pin, expected_pin);
        let oracle = prep_record(&s, n);
        assert_eq!(wire::bytes(&oracle), before);
        assert_eq!(prep_pin(&oracle), expected_pin);
        for workers in [1, 2, 32] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    assert_eq!(rayon::current_num_threads(), workers);
                    let decoded = trust::decode_srs(&before, n, pin).unwrap();
                    assert_eq!(decoded, s);
                    assert_eq!(
                        wire::bytes(&trust::srs_record(&decoded, n).unwrap()),
                        before
                    );
                    assert_eq!(trust::srs_digest(&decoded, n).unwrap(), pin);
                    let mut wrong = pin;
                    wrong[0] ^= 1;
                    assert!(trust::decode_srs(&before, n, wrong).is_err());
                });
        }
        println!("SRS_R16 n={n} bytes={} pin={pin:02x?}", before.len());
        if let Some(dir) = std::env::var_os("SRS_VALIDATION_EVIDENCE") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(format!("n{n}.r16")), &before).unwrap();
            std::fs::write(dir.join(format!("n{n}.pin")), pin).unwrap();
        }
    }
}

// Frozen test-only R16 encoder. No validation or SRS generation; use only after
// decode_srs succeeded. Keep all encoding/assertions outside the decode clock.
fn prep_record(s: &snarkpack_native::srs::GenericSRS<Bn254>, capacity: usize) -> Vec<u64> {
    use ark04_ff::PrimeField;
    let g = |p: &ark04_bn254::G1Affine| {
        let mut w = vec![u64::from(p.infinity)];
        if p.infinity { w.resize(9, 0); }
        else { w.extend(p.x.into_bigint().0); w.extend(p.y.into_bigint().0); }
        prep_record_words(4, &w)
    };
    let h = |p: &ark04_bn254::G2Affine| {
        let mut w = vec![u64::from(p.infinity)];
        if p.infinity { w.resize(17, 0); }
        else {
            for c in [p.x.c0, p.x.c1, p.y.c0, p.y.c1] { w.extend(c.into_bigint().0); }
        }
        prep_record_words(5, &w)
    };
    let sequence = |items: Vec<Vec<u64>>| {
        let mut w = vec![items.len() as u64];
        for item in items { w.extend(item); }
        prep_record_words(9, &w)
    };
    prep_record_words(16, &[
        prep_label(b"BN254"),
        prep_record_words(15, &flock_bn254::BASE_MODULUS),
        prep_record_words(15, &flock_bn254::SCALAR_MODULUS),
        prep_record_words(1, &[capacity as u64]),
        sequence(s.g_alpha_powers.iter().map(g).collect()),
        sequence(s.h_alpha_powers.iter().map(h).collect()),
        sequence(s.g_beta_powers.iter().map(g).collect()),
        sequence(s.h_beta_powers.iter().map(h).collect()),
    ].concat())
}

fn prep_record_words(tag: u64, payload: &[u64]) -> Vec<u64> {
    let mut out = vec![tag, payload.len() as u64];
    out.extend_from_slice(payload);
    out
}

fn prep_label(label: &[u8]) -> Vec<u64> {
    let mut words = vec![label.len() as u64];
    for chunk in label.chunks(8) {
        let mut word = [0; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        words.push(u64::from_le_bytes(word));
    }
    prep_record_words(8, &words)
}

fn prep_pin(record: &[u64]) -> [u8; 32] {
    let mut sequence = vec![1];
    sequence.extend_from_slice(record);
    let preimage = [prep_label(b"flock-bn254-snarkpack"), prep_label(b"srs"),
        prep_record_words(9, &sequence)].concat();
    *blake3::hash(&wire::bytes(&preimage)).as_bytes()
}

#[test]
#[ignore = "setup-only retained 65536 SRS; controller lane release and explicit paths/hash required"]
fn measure_retained_65536_decode_prep() {
    use std::{hint::black_box, path::PathBuf, time::Instant};
    const CAPACITY: usize = 65536;
    let path = PathBuf::from(std::env::var_os("SRS_PREP_RETAINED_R16").expect("retained R16 path"));
    let pin_path = PathBuf::from(std::env::var_os("SRS_PREP_RETAINED_PIN").expect("separate caller pin path"));
    assert_ne!(std::fs::canonicalize(&path).unwrap(), std::fs::canonicalize(&pin_path).unwrap());
    let expected_hash = std::env::var("SRS_PREP_EXPECTED_BLAKE3").expect("controller's frozen R16 BLAKE3 hex");
    let bytes = std::fs::read(&path).unwrap();
    let pin_bytes = std::fs::read(&pin_path).unwrap();
    let pin: [u8; 32] = pin_bytes.as_slice().try_into().expect("caller pin exactly 32 raw bytes");
    assert_eq!(bytes.len(), 264 + 960 * CAPACITY);
    let hash = blake3::hash(&bytes).to_hex().to_string();
    assert_eq!(hash, expected_hash, "must use same retained input before/after");
    let words: Vec<u64> = bytes.chunks_exact(8)
        .map(|w| u64::from_le_bytes(w.try_into().unwrap())).collect();
    assert_eq!(prep_pin(&words), pin, "independent frozen transcript pin oracle");
    drop(words);

    let verify = |decoded: &snarkpack_native::srs::GenericSRS<Bn254>| {
        assert_eq!([
            decoded.g_alpha_powers.len(), decoded.h_alpha_powers.len(),
            decoded.g_beta_powers.len(), decoded.h_beta_powers.len(),
        ], [2 * CAPACITY; 4]);
        let record = prep_record(decoded, CAPACITY);
        let canonical = wire::bytes(&record);
        assert_eq!(canonical, bytes);
        assert_eq!(blake3::hash(&canonical).to_hex().to_string(), hash);
        assert_eq!(prep_pin(&record), pin);
    };
    let warmup = trust::decode_srs(black_box(&bytes), CAPACITY, black_box(pin)).unwrap();
    verify(&warmup);
    drop(warmup);
    for sample in 0..3 {
        let start = Instant::now();
        let decoded = trust::decode_srs(black_box(&bytes), CAPACITY, black_box(pin));
        let decode_ns = start.elapsed().as_nanos();
        let decoded = decoded.unwrap();
        verify(&decoded);
        println!("SRS_PREP_DECODE capacity={CAPACITY} sample={sample} decode_ns={decode_ns} bytes={} blake3={hash} pin={pin:02x?} workers={}",
            bytes.len(), rayon::current_num_threads());
    }
    assert_eq!(std::fs::read(&path).unwrap(), bytes, "retained SRS unchanged");
    assert_eq!(std::fs::read(&pin_path).unwrap(), pin_bytes, "caller pin unchanged");
}
