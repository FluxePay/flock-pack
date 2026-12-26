
#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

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
