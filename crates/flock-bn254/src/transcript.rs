//! Fixed, word-aligned BLAKE3 tree and XOF schedule. Native calls supply advice only.
use crate::{
    SCALAR_MODULUS,
    extension::{Context, Element},
    group::Point,
    tables::{BooleanBuilder, BooleanTable, Gate},
    trace::{BigUint, CircuitBuilder, PrimeField, Wire},
};
use flock_prover::r1cs_hashes::blake3 as hash;

pub(crate) const DOMAIN: &[u8] = b"ordinary-bn254-groth16";

pub(crate) fn compression(inputs: &[u64]) -> hash::Compression {
    assert_eq!(inputs.len(), 14);
    let split = |words: &[u64]| {
        words
            .iter()
            .flat_map(|&w| [w as u32, (w >> 32) as u32])
            .collect::<Vec<_>>()
    };
    (
        split(&inputs[..4]).try_into().unwrap(),
        split(&inputs[4..12]).try_into().unwrap(),
        inputs[12],
        inputs[13] as u32,
        (inputs[13] >> 32) as u32,
    )
}

pub(crate) fn compression_row(inputs: &[u64], outputs: Option<&[u64]>) -> Vec<bool> {
    let (cv, m, counter, len, flags) = compression(inputs);
    let mut z = hash::build_block_witness(&cv, &m, counter, len, flags);
    if let Some(outputs) = outputs {
        assert_eq!(outputs.len(), 8);
        for (i, &word) in outputs.iter().enumerate() {
            let base = if i < 4 {
                hash::OUT_LO_BASE + i * 64
            } else {
                hash::OUT_HI_BASE + (i - 4) * 64
            };
            for bit in 0..64 {
                z[base + bit] = (word >> bit) & 1 != 0;
            }
        }
    }
    z
}

pub(crate) fn evaluate(inputs: &[u64]) -> Vec<u64> {
    let z = compression_row(inputs, None);
    (0..8)
        .map(|i| {
            let base = if i < 4 {
                hash::OUT_LO_BASE + i * 64
            } else {
                hash::OUT_HI_BASE + (i - 4) * 64
            };
            (0..64).fold(0, |v, bit| v | ((z[base + bit] as u64) << bit))
        })
        .collect()
}

pub(crate) fn hash_table() -> BooleanTable {
    // The external template owns its sparse equations and packed evaluator.
    BooleanTable {
        gates: Vec::new(),
        one: hash::Z_CONST_POS,
        r1cs: hash::build_block_r1cs(3),
    }
}

pub(crate) fn bridge_builder() -> BooleanBuilder {
    let mut b = BooleanBuilder::new(384);
    for i in 64..128 {
        b.gates[i] = Gate::Linear(vec![]);
        b.gates[128 + i] = Gate::Linear(vec![]);
    }
    for i in 0..64 {
        b.gates[256 + i] = Gate::Linear(vec![i]);
        b.gates[320 + i] = Gate::Linear(vec![128 + i]);
    }
    b
}

#[cfg(test)]
fn bridge_table() -> BooleanTable {
    bridge_builder().finish()
}

#[derive(Clone)]
struct Output {
    cv: [Wire; 4],
    message: [Wire; 8],
    counter: u64,
    len: u32,
    flags: u32,
}
impl Output {
    fn compress(&self, b: &CircuitBuilder, root_counter: Option<u64>) -> Vec<Wire> {
        let mut inputs = self.cv.to_vec();
        inputs.extend(self.message);
        inputs.push(b.add_constant_64(root_counter.unwrap_or(self.counter)));
        let flags = self.flags | if root_counter.is_some() { 8 } else { 0 };
        inputs.push(b.add_constant_64(self.len as u64 | ((flags as u64) << 32)));
        b.compress(inputs)
    }
    fn cv(&self, b: &CircuitBuilder) -> [Wire; 4] {
        self.compress(b, None)[..4].try_into().unwrap()
    }
}
fn iv(b: &CircuitBuilder) -> [Wire; 4] {
    std::array::from_fn(|i| {
        b.add_constant_64(
            hash::BLAKE3_IV[2 * i] as u64 | ((hash::BLAKE3_IV[2 * i + 1] as u64) << 32),
        )
    })
}
fn subtree(b: &CircuitBuilder, words: &[Wire], first_chunk: usize) -> Output {
    if words.len() <= 128 {
        let mut cv = iv(b);
        let blocks = words.len().div_ceil(8).max(1);
        for block in 0..blocks {
            let start = block * 8;
            let live = words.len().saturating_sub(start).min(8);
            let mut message = [b.add_constant_64(0); 8];
            message[..live].copy_from_slice(&words[start..start + live]);
            let output = Output {
                cv,
                message,
                counter: first_chunk.try_into().expect("chunk count"),
                len: (live * 8) as u32,
                flags: u32::from(block == 0) | if block + 1 == blocks { 2 } else { 0 },
            };
            if block + 1 == blocks {
                return output;
            }
            cv = output.cv(b);
        }
        unreachable!()
    }
    let chunks = words.len().div_ceil(128);
    let left_chunks = chunks.next_power_of_two() / 2;
    let split = left_chunks * 128;
    let left = subtree(b, &words[..split], first_chunk).cv(b);
    let right = subtree(b, &words[split..], first_chunk + left_chunks).cv(b);
    let mut message = [0; 8];
    message[..4].copy_from_slice(&left);
    message[4..].copy_from_slice(&right);
    Output {
        cv: iv(b),
        message,
        counter: 0,
        len: 64,
        flags: 4,
    }
}

pub(crate) fn xof(b: &CircuitBuilder, words: &[Wire], output_words: usize) -> Vec<Wire> {
    assert!(output_words > 0);
    let root = subtree(b, words, 0);
    let mut out = Vec::with_capacity(output_words);
    for counter in 0..output_words.div_ceil(8) {
        out.extend(root.compress(b, Some(counter.try_into().unwrap())));
    }
    out.truncate(output_words);
    out
}

pub(crate) fn coefficient(b: &CircuitBuilder, lo: Wire, hi: Wire) -> BigUint {
    let zero = b.add_constant_64(0);
    let u = BigUint {
        limbs: vec![lo, hi, zero, zero],
    };
    let one = BigUint {
        limbs: vec![b.add_constant_64(1), zero, zero, zero],
    };
    PrimeField::new(b, SCALAR_MODULUS).add(b, &u, &one)
}

pub(crate) fn point_words<E: Element>(c: &Context<'_>, point: &Point<E>) -> Vec<Wire> {
    let mut words = vec![c.b.select(
        point.is_infinity(c),
        c.b.add_constant_64(1),
        c.b.add_constant_64(0),
    )];
    words.extend(point.wires());
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::OpKind;

    #[test]
    fn weighted_transcript_vectors() {
        for bytes in [
            0, 8, 56, 64, 72, 1016, 1024, 1032, 1288, 1600, 1912, 2224, 4096, 4104,
        ] {
            let b = CircuitBuilder::new();
            let input = BigUint::new_witness(&b, bytes / 8);
            let output = xof(&b, &input.limbs, 26);
            let trace = b.build();
            let mut w = trace.new_witness_filler();
            let raw = (0..bytes).map(|i| (i * 173 + 19) as u8).collect::<Vec<_>>();
            let words = raw
                .chunks_exact(8)
                .map(|v| u64::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>();
            input.populate_limbs(&mut w, &words);
            trace.populate_wire_witness(&mut w);
            let actual = output
                .iter()
                .flat_map(|&i| w[i].to_le_bytes())
                .collect::<Vec<_>>();
            let mut expected = vec![0; 208];
            blake3::Hasher::new()
                .update(&raw)
                .finalize_xof()
                .fill(&mut expected);
            assert_eq!(actual, expected, "bytes={bytes}");
        }
        for (batch, count) in [(2, 22), (3, 26), (4, 31), (5, 38), (11, 69)] {
            let b = CircuitBuilder::new();
            let input = BigUint::new_witness(&b, (664 + 312 * batch) / 8);
            xof(&b, &input.limbs, 2 * batch);
            let trace = b.build();
            assert_eq!(
                trace
                    .ops
                    .iter()
                    .filter(|o| o.kind == OpKind::Blake3)
                    .count(),
                count,
                "B={batch}"
            );
        }
    }

    #[test]
    fn weighted_coefficient_all_ones() {
        let b = CircuitBuilder::new();
        let input = BigUint::new_witness(&b, 2);
        let rho = coefficient(&b, input.limbs[0], input.limbs[1]);
        let trace = b.build();
        let mut w = trace.new_witness_filler();
        input.populate_limbs(&mut w, &[u64::MAX; 2]);
        trace.populate_wire_witness(&mut w);
        assert_eq!(
            rho.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>(),
            [0, 0, 1, 0]
        );
        assert!(trace.satisfies(&w));
        for bad in [[0; 4], [0, 0, 2, 0], SCALAR_MODULUS] {
            rho.populate_limbs(&mut w, &bad);
            assert!(!trace.satisfies(&w));
        }
    }

    #[test]
    fn weighted_hash_bridge_matrices() {
        let bridge = bridge_table();
        assert_eq!(bridge.r1cs.k(), 512);
        let mut z = vec![false; 512];
        z[0] = true;
        z[191] = true;
        bridge.fill(&mut z);
        assert!(bridge.satisfies(&z));
        for bit in [64, 192, 256, 383, 384] {
            z[bit] ^= true;
            assert!(!bridge.satisfies(&z));
            z[bit] ^= true;
        }
        let table = hash_table();
        let inputs = [0x123456789abcdef0; 14];
        let outputs = evaluate(&inputs);
        let mut z = compression_row(&inputs, Some(&outputs));
        assert!(table.satisfies(&z));
        for bit in [
            0,
            hash::M_BASE,
            hash::T_LO_BASE,
            hash::BLEN_BASE,
            hash::FLAGS_BASE,
            hash::OUT_LO_BASE,
            hash::OUT_HI_BASE,
            hash::Z_CONST_POS,
        ] {
            z[bit] ^= true;
            assert!(!table.satisfies(&z));
            z[bit] ^= true;
        }
        let mut supplied = outputs;
        supplied[7] ^= 1;
        assert!(!table.satisfies(&compression_row(&inputs, Some(&supplied))));
    }
}
