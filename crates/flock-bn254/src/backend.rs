//! Balanced bounded tables, word-aligned IO, and production Flock composition.
use crate::transcript::{self, DOMAIN};
use crate::weighted_scalar::ScalarTable;
use crate::{
    tables::{
        ArithmeticTable, BooleanBuilder, BooleanTable, Fp2MulTable, Fp2NonresidueTable, Gate, Kind,
        LinearTable, Select16Table,
    },
    trace::{FieldModulus, OpKind, Trace, WitnessFiller, WordKind, WordTable, integer},
};
use flock_core::{
    circuit::{Cell, CellSpace, Circuit},
    field::F128,
    pcs::{Commitment, PcsParams, ligerito::LigeritoProfile},
    proof::R1csProofCircuitMerged,
    schedule::{IoWord, Registry, TableType},
    union::{SlotWitnessDest, UnionInstance},
    verifier::verify_ligerito_union_circuit,
};
use flock_prover::r1cs_hashes::blake3 as hash;
use flock_prover::{
    challenger::FsChallenger,
    prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit},
};
use rayon::prelude::*;
use std::{collections::HashMap, sync::Mutex, time::Instant};
enum Source {
    Arithmetic(ArithmeticTable),
    Word(WordTable),
    Hash,
    Bridge,
    Scalar(ScalarTable),
    Fp2Mul(Fp2MulTable),
    Fp2Nonresidue(Fp2NonresidueTable),
    Linear(LinearTable),
    Select16(Select16Table),
}
struct Template {
    kind: OpKind,
    source: Source,
    table: BooleanTable,
    pack: usize,
    base_k: usize,
    ports: Vec<usize>,
    operations: Vec<usize>,
    program: GateProgram,
    #[cfg(test)]
    task_rows: Mutex<Vec<usize>>,
    #[cfg(test)]
    scalar_rows: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    stored_words: std::sync::atomic::AtomicUsize,
}
fn expanded(i: usize) -> usize {
    if i < 1024 {
        (i / 64) * 128 + i % 64
    } else {
        i + 1024
    }
}
fn mapped(g: &Gate, map: impl Fn(usize) -> usize) -> Gate {
    let e = |v: &Vec<usize>| v.iter().copied().map(&map).collect();
    match g {
        Gate::Input => Gate::Input,
        Gate::Linear(a) => Gate::Linear(e(a)),
        Gate::Zero(a) => Gate::Zero(e(a)),
        Gate::Product(a, b) => Gate::Product(e(a), e(b)),
    }
}
/// Bit-plane lanes per column: each lane holds 64 rows.
const LANES: usize = 4;
/// Rows evaluated per gate-program pass.
const ROWS: usize = 64 * LANES;
/// One column's bits for `ROWS` rows; lane `t` holds rows `64t..64t + 64`.
type Plane = [u64; LANES];

fn xor(x: Plane, y: Plane) -> Plane {
    std::array::from_fn(|t| x[t] ^ y[t])
}

fn and(x: Plane, y: Plane) -> Plane {
    std::array::from_fn(|t| x[t] & y[t])
}

/// Exchange the bit and row axes of `LANES` 64 by 64 Boolean tiles at once:
/// lane `t` of `tiles[i]` is word `i` of tile `t`.
fn transpose(tiles: &mut [Plane; 64]) {
    for (shift, mask) in [
        (1, 0x5555_5555_5555_5555),
        (2, 0x3333_3333_3333_3333),
        (4, 0x0f0f_0f0f_0f0f_0f0f),
        (8, 0x00ff_00ff_00ff_00ff),
        (16, 0x0000_ffff_0000_ffff),
        (32, 0x0000_0000_ffff_ffff),
    ] {
        for block in tiles.chunks_exact_mut(2 * shift) {
            let (low, high) = block.split_at_mut(shift);
            for (x, y) in low.iter_mut().zip(high) {
                for t in 0..LANES {
                    let d = ((x[t] >> shift) ^ y[t]) & mask;
                    x[t] ^= d << shift;
                    y[t] ^= d;
                }
            }
        }
    }
}

/// Exchange the byte and word axes of `LANES` 8 by 8 byte tiles at once:
/// lane `t` of `tiles[j]` is word `j` of tile `t`.
fn transpose_bytes(tiles: &mut [Plane; 8]) {
    for (shift, mask) in [(8, 0x00ff_00ff_00ff_00ff), (16, 0x0000_ffff_0000_ffff), (32, 0x0000_0000_ffff_ffff)] {
        let distance = shift / 8;
        for block in tiles.chunks_exact_mut(2 * distance) {
            let (low, high) = block.split_at_mut(distance);
            for (x, y) in low.iter_mut().zip(high) {
                for t in 0..LANES {
                    let d = ((x[t] >> shift) ^ y[t]) & mask;
                    x[t] ^= d << shift;
                    y[t] ^= d;
                }
            }
        }
    }
}

/// Ring of recent expression values kept after the bit planes.
const RING: usize = 1024;
/// Recent expressions remembered per term when choosing a base.
const RECENT: usize = 4;

#[derive(Clone, Copy)]
enum Step {
    Input,
    Linear,
    Product,
    Zero,
}

/// `Gate` evaluation flattened into one source list per operand expression,
/// in gate order. A source is a bit plane (below `planes`) or ring slot
/// `planes + e % RING`, which holds expression `e` once evaluated. An
/// expression starts from the recent expression with the smallest symmetric
/// difference and XORs that difference, which equals XORing its own terms.
struct GateProgram {
    steps: Vec<Step>,
    ends: Vec<u32>,
    sources: Vec<u32>,
    planes: usize,
}

impl GateProgram {
    fn new(gates: &[Gate], planes: usize) -> Self {
        let mut program = Self {
            steps: Vec::with_capacity(gates.len()),
            ends: vec![0],
            sources: Vec::new(),
            planes,
        };
        let mut window = vec![Vec::new(); RING];
        let mut recent = vec![[u32::MAX; RECENT]; planes];
        let mut terms = Vec::new();
        for (i, gate) in gates.iter().enumerate() {
            let mut compile = |x: &[usize]| program.push(x, i, &mut window, &mut recent, &mut terms);
            let step = match gate {
                Gate::Input => Step::Input,
                Gate::Linear(x) => {
                    compile(&x[..]);
                    Step::Linear
                }
                Gate::Product(x, y) => {
                    compile(&x[..]);
                    compile(&y[..]);
                    Step::Product
                }
                Gate::Zero(x) => {
                    compile(&x[..]);
                    Step::Zero
                }
            };
            program.steps.push(step);
        }
        program
    }

    fn push(
        &mut self,
        expr: &[usize],
        gate: usize,
        window: &mut [Vec<u32>],
        recent: &mut [[u32; RECENT]],
        terms: &mut Vec<u32>,
    ) {
        let e = self.ends.len() - 1;
        // Equal terms cancel under XOR.
        terms.clear();
        terms.extend(expr.iter().map(|&t| {
            assert!(t < gate, "gate operands must read earlier gates");
            t as u32
        }));
        terms.sort_unstable();
        let mut kept = 0;
        for j in 0..terms.len() {
            if kept > 0 && terms[kept - 1] == terms[j] {
                kept -= 1;
            } else {
                terms[kept] = terms[j];
                kept += 1;
            }
        }
        terms.truncate(kept);
        let mut base = None;
        let mut cost = terms.len();
        if terms.len() > 1 {
            for anchor in [terms[terms.len() - 1], terms[terms.len() - 2], terms[0]] {
                for &c in &recent[anchor as usize] {
                    if c == u32::MAX || e - c as usize >= RING || cost < 2 {
                        continue;
                    }
                    if let Some(d) = difference_len(terms, &window[c as usize % RING], cost - 2) {
                        cost = d + 1;
                        base = Some(c as usize);
                    }
                }
            }
        }
        match base {
            Some(c) => {
                self.sources.push((self.planes + c % RING) as u32);
                push_difference(terms, &window[c % RING], &mut self.sources);
            }
            None => self.sources.extend_from_slice(terms),
        }
        self.ends.push(self.sources.len() as u32);
        for &t in terms.iter() {
            let r = &mut recent[t as usize];
            r.rotate_right(1);
            r[0] = e as u32;
        }
        let slot = &mut window[e % RING];
        slot.clear();
        slot.extend_from_slice(terms);
    }

    /// Evaluates `gates` over `ROWS`-row bit planes, writing their A/B
    /// planes from `a[0]`, `b[0]`; `next` is the first expression of
    /// `gates.start`. `v` holds the planes, then the ring.
    fn run(
        &self,
        gates: std::ops::Range<usize>,
        next: &mut usize,
        mask: Plane,
        v: &mut [Plane],
        a: &mut [Plane],
        b: &mut [Plane],
    ) {
        let first = gates.start;
        for i in gates {
            let j = i - first;
            match self.steps[i] {
                Step::Input => {
                    a[j] = v[i];
                    b[j] = v[i];
                }
                Step::Linear => {
                    let x = self.eval(next, v);
                    a[j] = x;
                    b[j] = mask;
                    v[i] = and(x, mask);
                }
                Step::Product => {
                    let x = self.eval(next, v);
                    let y = self.eval(next, v);
                    a[j] = x;
                    b[j] = y;
                    v[i] = and(x, y);
                }
                Step::Zero => {
                    let x = self.eval(next, v);
                    a[j] = mask;
                    b[j] = x;
                }
            }
        }
    }

    fn eval(&self, next: &mut usize, v: &mut [Plane]) -> Plane {
        let e = *next;
        *next += 1;
        let sources = &self.sources[self.ends[e] as usize..self.ends[e + 1] as usize];
        let x = sources.iter().fold([0; LANES], |x, &s| xor(x, v[s as usize]));
        v[self.planes + e % RING] = x;
        x
    }
}

/// Size of the symmetric difference of two sorted sets, if at most `max`.
fn difference_len(a: &[u32], b: &[u32], max: usize) -> Option<usize> {
    let (mut i, mut j, mut d) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
                continue;
            }
        }
        d += 1;
        if d > max {
            return None;
        }
    }
    d += a.len() - i + b.len() - j;
    (d <= max).then_some(d)
}

fn push_difference(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
}

fn insert_word(planes: &mut [Plane], offset: usize, row: usize, word: u64) {
    for bit in 0..64 {
        planes[offset + bit][row / 64] |= ((word >> bit) & 1) << (row % 64);
    }
}

fn eval_planes(expr: &[usize], z: &[Plane]) -> Plane {
    expr.iter().fold([0; LANES], |v, &i| xor(v, z[i]))
}

fn partition_columns_ranges<'a>(
    buffer: &'a mut [F128],
    rows: usize,
    used_words: usize,
    ranges: &[(usize, usize, usize)],
) -> Vec<Vec<&'a mut [F128]>> {
    let mut tasks = (0..ranges.len())
        .map(|_| Vec::with_capacity(used_words))
        .collect::<Vec<_>>();
    for column in buffer[..used_words * rows].chunks_exact_mut(rows) {
        let mut rest = column;
        let mut cursor = 0usize;
        for (task, &(first, _, end)) in tasks.iter_mut().zip(ranges) {
            let (_, tail) = rest.split_at_mut(first - cursor);
            let (part, tail) = tail.split_at_mut(end - first);
            task.push(part);
            rest = tail;
            cursor = end;
        }
    }
    tasks
}

impl Template {
    fn new(kind: OpKind, operations: Vec<usize>, capacity: usize) -> Self {
        if kind == OpKind::Blake3 {
            assert!(operations.len() <= capacity, "hash capacity");
            return Self {
                kind,
                source: Source::Hash,
                table: transcript::hash_table(),
                pack: 1,
                base_k: hash::K,
                ports: hash::io_schema().iter().map(|p| p.word_col).collect(),
                operations,
                program: GateProgram::new(&[], 0),
                #[cfg(test)]
                task_rows: Mutex::new(Vec::new()),
                #[cfg(test)]
                scalar_rows: std::sync::atomic::AtomicUsize::new(0),
                #[cfg(test)]
                stored_words: std::sync::atomic::AtomicUsize::new(0),
            };
        }
        let pack = operations.len().div_ceil(capacity).next_power_of_two();
        let (source, base, ports) = match kind {
            OpKind::Fp2Mul => {
                let source = Fp2MulTable::new();
                let mut b = BooleanBuilder::new(source.table.one);
                b.gates = source.table.gates.clone();
                (Source::Fp2Mul(source), b.finish(), (0..24).collect())
            }
            OpKind::Fp2Nonresidue => {
                let source = Fp2NonresidueTable::new();
                let mut b = BooleanBuilder::new(source.table.one);
                b.gates = source.table.gates.clone();
                (Source::Fp2Nonresidue(source), b.finish(), (0..16).collect())
            }
            kind if kind.linear().is_some() => {
                let (inputs, outputs) = kind.linear().unwrap();
                let source = LinearTable::new(inputs, outputs);
                let mut b = BooleanBuilder::new(source.table.one);
                b.gates = source.table.gates.clone();
                let ports = (0..4 * (inputs + outputs.len())).collect();
                (Source::Linear(source), b.finish(), ports)
            }
            OpKind::Select16 => {
                let source = Select16Table::new();
                let mut b = BooleanBuilder::new(source.table.one);
                b.gates = source.table.gates.clone();
                (Source::Select16(source), b.finish(), (0..Select16Table::PORTS).collect())
            }
            OpKind::Field(modulus, k) => {
                let source = ArithmeticTable::new(k, modulus.limbs());
                let old = &source.table;
                let mut b = BooleanBuilder::new(2048);
                b.gates = vec![Gate::Linear(vec![]); old.gates.len() + 1024];
                b.one = expanded(old.one);
                for (i, g) in old.gates.iter().enumerate() {
                    b.gates[expanded(i)] = mapped(g, expanded);
                }
                let base = b.finish();
                (
                    Source::Arithmetic(source),
                    base,
                    (0..8).chain(12..16).collect::<Vec<_>>(),
                )
            }
            OpKind::Word(k) => {
                let source = WordTable::new(k);
                let mut b = BooleanBuilder::new(source.table.one);
                b.gates = source.table.gates.clone();
                let base = b.finish();
                let ports = (0..source.inputs + source.outputs).collect();
                (Source::Word(source), base, ports)
            }
            OpKind::WeightedMac => {
                let source = ScalarTable::new();
                let mut b = BooleanBuilder::new(source.table.one);
                b.gates = source.table.gates.clone();
                (
                    Source::Scalar(source),
                    b.finish(),
                    (0..12).chain(16..20).collect(),
                )
            }
            OpKind::Bridge => (Source::Bridge, transcript::bridge_table(), vec![0, 1, 2]),
            _ => unreachable!(),
        };
        let base_k = base.r1cs.k();
        let mut b = BooleanBuilder::new(base.one);
        b.gates.clear();
        for lane in 0..pack {
            let offset = lane * base_k;
            for (i, g) in base.gates.iter().enumerate() {
                b.gates.push(if lane > 0 && i == base.one {
                    Gate::Linear(vec![base.one])
                } else {
                    mapped(g, |i| i + offset)
                });
            }
            if lane + 1 < pack {
                b.gates.resize((lane + 1) * base_k, Gate::Linear(vec![]));
            }
        }
        let table = b.finish();
        let program = GateProgram::new(&table.gates, table.r1cs.k());
        let template = Self {
            kind,
            source,
            table,
            pack,
            base_k,
            ports,
            operations,
            program,
            #[cfg(test)]
            task_rows: Mutex::new(Vec::new()),
            #[cfg(test)]
            scalar_rows: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            stored_words: std::sync::atomic::AtomicUsize::new(0),
        };
        if template.restores_outputs() {
            let bits = template.output_bits();
            for lane in 0..pack {
                for bit in 0..bits {
                    assert!(
                        matches!(template.table.gates[template.output_index(lane, bit)], Gate::Input),
                        "supplied outputs must be input gates"
                    );
                }
            }
        }
        template
    }
    fn io(&self) -> Vec<IoWord> {
        if matches!(self.source, Source::Hash) {
            return hash::io_schema();
        }
        (0..self.pack)
            .flat_map(|j| {
                self.ports
                    .iter()
                    .map(move |&p| IoWord::output(j * self.base_k / 128 + p))
            })
            .collect()
    }
    fn row(&self, trace: &Trace, w: &WitnessFiller, row: usize) -> Vec<bool> {
        #[cfg(test)]
        self.scalar_rows
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if matches!(self.source, Source::Hash) {
            let op = &trace.ops[self.operations[row]];
            let inputs = op.inputs.iter().map(|&i| w[i]).collect::<Vec<_>>();
            let outputs = op.outputs.iter().map(|&i| w[i]).collect::<Vec<_>>();
            return transcript::compression_row(&inputs, Some(&outputs));
        }
        let mut z = vec![false; self.table.r1cs.k()];
        for lane in 0..self.pack {
            let op = self
                .operations
                .get(row * self.pack + lane)
                .map(|&i| &trace.ops[i]);
            let inputs = op
                .map(|op| op.inputs.iter().map(|&i| w[i]).collect::<Vec<_>>())
                .unwrap_or_default();
            let outputs = op
                .map(|op| op.outputs.iter().map(|&i| w[i]).collect::<Vec<_>>())
                .unwrap_or_default();
            let base = match &self.source {
                Source::Fp2Mul(table) => {
                    if op.is_some() { table.witness(&inputs, &outputs) }
                    else { table.witness(&[0;16], &[0;8]) }
                }
                Source::Fp2Nonresidue(table) => {
                    if op.is_some() { table.witness(&inputs, &outputs) }
                    else { table.witness(&[0; 8], &[0; 8]) }
                }
                Source::Linear(table) => {
                    if op.is_some() { table.witness(&inputs, &outputs) }
                    else { table.witness(&vec![0; 4 * table.inputs], &vec![0; 4 * table.outputs.len()]) }
                }
                Source::Select16(table) => {
                    if op.is_some() { table.witness(&inputs, &outputs) }
                    else { table.witness(&[0; Select16Table::INPUT_WORDS], &[0; Select16Table::OUTPUT_WORDS]) }
                }
                Source::Hash => unreachable!(),
                Source::Scalar(table) => {
                    if op.is_some() {
                        table.witness(&inputs, &outputs)
                    } else {
                        let mut inputs = vec![0; 12];
                        inputs[0] = 1;
                        table.witness(&inputs, &[0; 4])
                    }
                }
                Source::Bridge => {
                    let table = transcript::bridge_table();
                    let mut z = vec![false; self.base_k];
                    for (j, &v) in inputs.iter().enumerate() {
                        for bit in 0..64 {
                            z[j * 128 + bit] = (v >> bit) & 1 != 0;
                        }
                    }
                    table.fill(&mut z);
                    z
                }
                Source::Arithmetic(table) => {
                    let (a, b, r) = if let Some(op) = op {
                        let a = integer(&inputs[..4]);
                        if op.kind == OpKind::InverseFq {
                            (a, integer(&outputs), 1u32.into())
                        } else {
                            (a, integer(&inputs[4..]), integer(&outputs))
                        }
                    } else {
                        (0u32.into(), 0u32.into(), 0u32.into())
                    };
                    let mut compact = table.witness(&a, &b);
                    for i in 0..256 {
                        compact[768 + i] = r.bit(i as u64);
                    }
                    let mut out = vec![false; self.base_k];
                    for (i, &v) in compact.iter().take(table.useful_bits()).enumerate() {
                        out[expanded(i)] = v;
                    }
                    out
                }
                Source::Word(table) => {
                    if op.is_some() {
                        table.witness(&inputs, &outputs)
                    } else {
                        let ins = vec![0; table.inputs];
                        let out = vec![
                            if matches!(self.kind, OpKind::Word(WordKind::Not | WordKind::Eq)) {
                                u64::MAX
                            } else {
                                0
                            };
                            table.outputs
                        ];
                        table.witness(&ins, &out)
                    }
                }
            };
            z[lane * self.base_k..(lane + 1) * self.base_k].copy_from_slice(&base);
        }
        z
    }
    fn fill(
        &self,
        trace: &Trace,
        w: &WitnessFiller,
        nu: usize,
        dst: SlotWitnessDest<'_>,
    ) -> Vec<u8> {
        self.fill_inner(trace, w, nu, dst, true)
    }

    #[allow(dead_code)]
    fn fill_without_stripe(
        &self,
        trace: &Trace,
        w: &WitnessFiller,
        nu: usize,
        dst: SlotWitnessDest<'_>,
    ) {
        let stripe = self.fill_inner(trace, w, nu, dst, false);
        if !stripe.is_empty() {
            flock_core::scratch::give_u8(stripe);
        }
    }

    fn fill_inner(
        &self,
        trace: &Trace,
        w: &WitnessFiller,
        nu: usize,
        dst: SlotWitnessDest<'_>,
        emit_stripe: bool,
    ) -> Vec<u8> {
        if matches!(self.source, Source::Hash) {
            let blocks = self
                .operations
                .iter()
                .map(|&i| {
                    transcript::compression(
                        &trace.ops[i]
                            .inputs
                            .iter()
                            .map(|&wire| w[wire])
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>();
            return hash::generate_witness_batch_major_partial_into(&blocks, nu, dst);
        }
        let k = self.table.r1cs.k();
        let rows = 1 << nu;
        let live_rows = self.operations.len().div_ceil(self.pack);
        // elide_padding_writes guarantees zeroed or unread dropped words.
        // Skip kernels read 512-bit windows: four packed rows. Below 64
        // rows, an 8192-bit window spans columns and can read their gaps.
        let elide = dst.elide_padding_writes && rows >= 64;
        let real_used_words = self.table.r1cs.useful_bits.div_ceil(128);
        // The union fold reads ceil(count / 8) stripe groups when stripes are
        // emitted. Direct dense-q lincheck skips stripe allocation entirely.
        let mut stripe = if emit_stripe {
            flock_core::scratch::take_u8(k * rows / 8)
        } else {
            Vec::new()
        };
        if !elide && live_rows < rows {
            for buf in [&mut *dst.z, &mut *dst.a, &mut *dst.b] {
                buf.par_chunks_exact_mut(rows).for_each(|col| {
                    col[live_rows..].fill(F128::ZERO);
                });
            }
            #[cfg(test)]
            self.stored_words.fetch_add(
                3 * (k / 128) * (rows - live_rows),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        if live_rows == 0 {
            return stripe;
        }
        if !elide && real_used_words < k / 128 {
            for buf in [&mut *dst.z, &mut *dst.a, &mut *dst.b] {
                buf[real_used_words * rows..]
                    .par_chunks_exact_mut(rows)
                    .for_each(|col| {
                        col[..live_rows].fill(F128::ZERO);
                    });
            }
            #[cfg(test)]
            self.stored_words.fetch_add(
                3 * (k / 128 - real_used_words) * live_rows,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        let clear_end = if elide {
            live_rows.next_multiple_of(4)
        } else {
            live_rows
        };
        let threads = rayon::current_num_threads().max(1);
        let chunk = if threads == 1 {
            live_rows
        } else if live_rows >= threads * ROWS {
            (live_rows / (threads * 4) / ROWS * ROWS).max(ROWS)
        } else {
            live_rows.div_ceil(threads).next_multiple_of(8).min(ROWS)
        };
        let mut ranges = Vec::with_capacity(live_rows.div_ceil(chunk));
        let mut first = 0;
        while first < live_rows {
            let task_live = (live_rows - first).min(chunk);
            let end = if first + chunk >= live_rows {
                clear_end
            } else {
                first + task_live
            };
            ranges.push((first, task_live, end));
            first += task_live;
        }
        let mut stripe_slices: Vec<&mut [u8]> = Vec::with_capacity(ranges.len());
        if emit_stripe {
            let mut stripe_rest = &mut stripe[..live_rows.div_ceil(8) * k];
            for &(_, task_live, _) in &ranges {
                let bytes = task_live.div_ceil(8) * k;
                let (part, tail) = stripe_rest.split_at_mut(bytes);
                stripe_slices.push(part);
                stripe_rest = tail;
            }
            debug_assert!(stripe_rest.is_empty());
        } else {
            stripe_slices.resize_with(ranges.len(), || &mut []);
        }
        let output_bits = self.output_bits();
        let zero_stripe_dead =
            emit_stripe && (!elide || !dst.dead_padding_unread) && real_used_words < k / 128;
        partition_columns_ranges(dst.z, rows, real_used_words, &ranges)
            .into_par_iter()
            .zip(partition_columns_ranges(dst.a, rows, real_used_words, &ranges))
            .zip(partition_columns_ranges(dst.b, rows, real_used_words, &ranges))
            .zip(stripe_slices.into_par_iter())
            .zip(ranges.into_par_iter())
            .for_each_init(
                || {
                    (
                        vec![[0u64; LANES]; k + RING],
                        vec![[0u64; LANES]; output_bits * self.pack],
                    )
                },
                |(z_buf, out_buf), ((((z, a), b), stripe), (first, task_live, end))| {
                    self.fill_rows(
                        trace,
                        w,
                        first,
                        task_live,
                        end - first,
                        real_used_words,
                        zero_stripe_dead,
                        [z, a, b],
                        stripe,
                        z_buf,
                        out_buf,
                    );
                },
            );
        stripe
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_rows(
        &self,
        trace: &Trace,
        w: &WitnessFiller,
        first: usize,
        count: usize,
        clear_end: usize,
        used_words: usize,
        zero_stripe_dead: bool,
        mut columns: [Vec<&mut [F128]>; 3],
        stripe: &mut [u8],
        mut z: &mut [Plane],
        mut outputs: &mut [Plane],
    ) {
        let k = self.table.r1cs.k();
        #[cfg(test)]
        self.task_rows.lock().unwrap().push(count);
        if clear_end > count {
            for column in columns.iter_mut().flatten() {
                column[count..clear_end].fill(F128::ZERO);
                #[cfg(test)]
                self.stored_words
                    .fetch_add(clear_end - count, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if zero_stripe_dead {
            for group in 0..count.div_ceil(8) {
                stripe[group * k + used_words * 128..(group + 1) * k].fill(0);
            }
        }
        if count == 0 {
            return;
        }
        let output_bits = self.output_bits();
        let clear_planes = used_words * 128;
        for start in (0..count).step_by(ROWS) {
            z[..clear_planes].fill([0; LANES]);
            outputs.fill([0; LANES]);
            let live = (count - start).min(ROWS);
            let mask: Plane = std::array::from_fn(|t| match live.saturating_sub(64 * t).min(64) {
                0 => 0,
                rows => u64::MAX >> (64 - rows),
            });
            z[self.table.one] = mask;
            for row in 0..live {
                for lane in 0..self.pack {
                    let offset = lane * self.base_k;
                    let op = self
                        .operations
                        .get((first + start + row) * self.pack + lane)
                        .map(|&i| &trace.ops[i]);
                    match &self.source {
                        Source::Fp2Mul(_) => {
                            let (inputs, out): ([u64; 16], [u64; 8]) = if let Some(op) = op {
                                assert_eq!((op.inputs.len(), op.outputs.len()), (16, 8));
                                (std::array::from_fn(|j| w[op.inputs[j]]),
                                 std::array::from_fn(|j| w[op.outputs[j]]))
                            } else { ([0; 16], [0; 8]) };
                            let (q,r) = Fp2MulTable::advice(&inputs);
                            for (j,&word) in inputs.iter().chain(&r).enumerate() {
                                insert_word(&mut z,offset+j*128,row,word);
                            }
                            for (j,&word) in q.iter().enumerate() {
                                insert_word(&mut z,offset+Fp2MulTable::QUOTIENT_BIT+j*64,row,word);
                            }
                            for (limb,&word) in out.iter().enumerate() {
                                insert_word(&mut outputs,lane*output_bits+limb*64,row,word);
                            }
                        }
                        Source::Fp2Nonresidue(_) => {
                            let (inputs, out): ([u64; 8], [u64; 8]) = if let Some(op) = op {
                                assert_eq!((op.inputs.len(), op.outputs.len()), (8, 8));
                                (
                                    std::array::from_fn(|j| w[op.inputs[j]]),
                                    std::array::from_fn(|j| w[op.outputs[j]]),
                                )
                            } else {
                                ([0; 8], [0; 8])
                            };
                            let (q, r) = Fp2NonresidueTable::advice(&inputs);
                            for (j, &word) in inputs.iter().chain(&r).enumerate() {
                                insert_word(&mut z, offset + j * 128, row, word);
                            }
                            for (j, &value) in q.iter().enumerate() {
                                for bit in 0..4 {
                                    z[offset + Fp2NonresidueTable::QUOTIENT_BIT + j * 4 + bit][row / 64] |=
                                        ((value >> bit) & 1) << (row % 64);
                                }
                            }
                            for (limb, &word) in out.iter().enumerate() {
                                insert_word(&mut outputs, lane * output_bits + limb * 64, row, word);
                            }
                        }
                        Source::Linear(table) => {
                            let n_in = 4 * table.inputs;
                            let n_out = 4 * table.outputs.len();
                            let mut inputs = [0u64; 64];
                            let mut out = [0u64; 64];
                            if let Some(op) = op {
                                for (j, &wire) in op.inputs.iter().enumerate() {
                                    inputs[j] = w[wire];
                                }
                                for (j, &wire) in op.outputs.iter().enumerate() {
                                    out[j] = w[wire];
                                }
                            }
                            let mut q = [0u64; 16];
                            let mut r = [0u64; 64];
                            LinearTable::advice_into(
                                table.inputs,
                                table.outputs,
                                &inputs[..n_in],
                                &mut q[..table.outputs.len()],
                                &mut r[..n_out],
                            );
                            for (j, &word) in inputs[..n_in].iter().chain(&r[..n_out]).enumerate() {
                                insert_word(&mut z, offset + j * 128, row, word);
                            }
                            let mut at = offset + table.quotient_bit();
                            for (combination, &value) in table.outputs.iter().zip(&q) {
                                for bit in 0..combination.quotient_bits() {
                                    z[at + bit][row / 64] |= ((value >> bit) & 1) << (row % 64);
                                }
                                at += combination.quotient_bits();
                            }
                            for (limb, &word) in out[..n_out].iter().enumerate() {
                                insert_word(&mut outputs, lane * output_bits + limb * 64, row, word);
                            }
                        }
                        Source::Select16(_) => {
                            if let Some(op) = op {
                                for (j, &wire) in op.inputs.iter().chain(&op.outputs).enumerate() {
                                    insert_word(&mut z, offset + j * 128, row, w[wire]);
                                }
                            }
                        }
                        Source::Hash => unreachable!(),
                        Source::Scalar(_) => {
                            let (inputs, out) = if let Some(op) = op {
                                (
                                    op.inputs.iter().map(|&i| w[i]).collect::<Vec<_>>(),
                                    op.outputs.iter().map(|&i| w[i]).collect::<Vec<_>>(),
                                )
                            } else {
                                let mut inputs = vec![0; 12];
                                inputs[0] = 1;
                                (inputs, vec![0; 4])
                            };
                            let (q, r) = ScalarTable::advice(&inputs);
                            let mut q = q.to_u64_digits();
                            q.resize(4, 0);
                            let mut r = r.to_u64_digits();
                            r.resize(4, 0);
                            for (j, &word) in inputs.iter().chain(&q).chain(&r).enumerate() {
                                insert_word(&mut z, offset + j * 128, row, word);
                            }
                            for (limb, &word) in out.iter().enumerate() {
                                insert_word(&mut outputs, lane * output_bits + limb * 64, row, word);
                            }
                        }
                        Source::Bridge => {
                            if let Some(op) = op {
                                for (j, &wire) in op.inputs.iter().enumerate() {
                                    insert_word(&mut z, offset + j * 128, row, w[wire]);
                                }
                            }
                        }
                        Source::Arithmetic(table) => {
                            let (left, right, result): ([u64; 4], [u64; 4], [u64; 4]) = if let Some(op) = op {
                                if op.kind == OpKind::InverseFq {
                                    (
                                        std::array::from_fn(|j| w[op.inputs[j]]),
                                        std::array::from_fn(|j| w[op.outputs[j]]),
                                        [1, 0, 0, 0],
                                    )
                                } else {
                                    (
                                        std::array::from_fn(|j| w[op.inputs[j]]),
                                        std::array::from_fn(|j| w[op.inputs[4 + j]]),
                                        std::array::from_fn(|j| w[op.outputs[j]]),
                                    )
                                }
                            } else {
                                ([0; 4], [0; 4], [0; 4])
                            };
                            let (q, r) = table.advice_limbs(left, right);
                            for (j, value) in [left, right, q, r].iter().enumerate() {
                                for (limb, &word) in value.iter().enumerate() {
                                    insert_word(&mut z, offset + (j * 4 + limb) * 128, row, word);
                                }
                            }
                            for (limb, &word) in result.iter().enumerate() {
                                insert_word(&mut outputs, lane * output_bits + limb * 64, row, word);
                            }
                        }
                        Source::Word(table) => {
                            if let Some(op) = op {
                                for (j, &wire) in op.inputs.iter().chain(&op.outputs).enumerate() {
                                    insert_word(&mut z, offset + j * 128, row, w[wire]);
                                }
                            } else if matches!(
                                self.kind,
                                OpKind::Word(WordKind::Not | WordKind::Eq)
                            ) {
                                insert_word(&mut z, offset + table.inputs * 128, row, u64::MAX);
                            }
                        }
                    }
                }
            }
            // Auxiliary bits follow the computed remainder; IO follows the
            // supplied trace. Supplied outputs sit on input gates, so they can
            // be compared before the gates are evaluated.
            let changed = self.restores_outputs()
                && (0..self.pack).any(|lane| {
                    (0..output_bits).any(|bit| {
                        z[self.output_index(lane, bit)] != outputs[lane * output_bits + bit]
                    })
                });
            let gates = self.table.gates.len();
            let mut next = 0;
            let mut a = [[0u64; LANES]; 128];
            let mut b = [[0u64; LANES]; 128];
            for word in 0..used_words {
                let range = (word * 128).min(gates)..((word + 1) * 128).min(gates);
                if range.len() < 128 {
                    a.fill([0; LANES]);
                    b.fill([0; LANES]);
                }
                self.program.run(range, &mut next, mask, &mut z, &mut a, &mut b);
                // Gates only read earlier gates: this word is final.
                if !changed {
                    let z = &z[word * 128..(word + 1) * 128];
                    self.store_word(word, start, live, [z, &a, &b], &mut columns, stripe);
                }
            }
            if changed {
                // Invalid IO must still receive its exact A/B.
                for lane in 0..self.pack {
                    for bit in 0..output_bits {
                        z[self.output_index(lane, bit)] = outputs[lane * output_bits + bit];
                    }
                }
                let mut a = vec![[0u64; LANES]; clear_planes];
                let mut b = vec![[0u64; LANES]; clear_planes];
                for i in 0..gates {
                    a[i] = eval_planes(&self.table.r1cs.a_0.rows[i], &z);
                    b[i] = eval_planes(&self.table.r1cs.b_0.rows[i], &z);
                }
                for word in 0..used_words {
                    let words = word * 128..(word + 1) * 128;
                    let planes = [&z[words.clone()], &a[words.clone()], &b[words]];
                    self.store_word(word, start, live, planes, &mut columns, stripe);
                }
            }
        }
    }

    /// Plane words XORed per 64-row block to evaluate the gate operands.
    #[cfg(test)]
    fn plane_reads(&self) -> usize {
        self.program.sources.len()
    }

    fn restores_outputs(&self) -> bool {
        matches!(
            self.source,
            Source::Arithmetic(_)
                | Source::Scalar(_)
                | Source::Fp2Mul(_)
                | Source::Fp2Nonresidue(_)
                | Source::Linear(_)
        )
    }

    /// Supplied output bits per lane.
    fn output_bits(&self) -> usize {
        match &self.source {
            Source::Fp2Mul(_) | Source::Fp2Nonresidue(_) => 512,
            Source::Linear(table) => 256 * table.outputs.len(),
            _ => 256,
        }
    }

    /// Plane of supplied output `bit` in `lane`; always an input gate.
    fn output_index(&self, lane: usize, bit: usize) -> usize {
        lane * self.base_k
            + match self.source {
                Source::Fp2Mul(_) => Fp2MulTable::OUTPUT_WORD * 128 + (bit / 64) * 128 + bit % 64,
                Source::Fp2Nonresidue(_) => {
                    Fp2NonresidueTable::OUTPUT_WORD * 128 + (bit / 64) * 128 + bit % 64
                }
                Source::Linear(ref table) => table.output_word() * 128 + (bit / 64) * 128 + bit % 64,
                Source::Scalar(_) => 2048 + (bit / 64) * 128 + bit % 64,
                _ => expanded(768 + bit),
            }
    }

    /// Writes 128-bit word `word` of the Z/A/B rows and of the lincheck
    /// stripe for the block at `start`, from the word's 128 planes each.
    fn store_word(
        &self,
        word: usize,
        start: usize,
        live: usize,
        planes: [&[Plane]; 3],
        columns: &mut [Vec<&mut [F128]>; 3],
        stripe: &mut [u8],
    ) {
        let k = self.table.r1cs.k();
        for (planes, dest) in planes.into_iter().zip(columns.iter_mut()) {
            let mut low: [Plane; 64] = planes[..64].try_into().unwrap();
            let mut high: [Plane; 64] = planes[64..].try_into().unwrap();
            transpose(&mut low);
            transpose(&mut high);
            #[cfg(test)]
            self.stored_words
                .fetch_add(live, std::sync::atomic::Ordering::Relaxed);
            for (row, value) in dest[word][start..start + live].iter_mut().enumerate() {
                *value = F128::new(low[row % 64][row / 64], high[row % 64][row / 64]);
            }
        }
        if stripe.is_empty() {
            return;
        }
        // Stripe group g holds byte g % 8 of lane g / 8 of every Z plane: one
        // 8 by 8 byte transpose per eight planes, gathered into one 128-byte
        // run per group before it is written.
        let mut runs = [[0u8; 128]; ROWS / 8];
        for (chunk, planes) in planes[0].chunks_exact(8).enumerate() {
            let mut tiles: [Plane; 8] = planes.try_into().unwrap();
            transpose_bytes(&mut tiles);
            for (group, run) in runs.iter_mut().enumerate() {
                run[chunk * 8..chunk * 8 + 8].copy_from_slice(&tiles[group % 8][group / 8].to_le_bytes());
            }
        }
        for (group, run) in runs[..live.div_ceil(8)].iter().enumerate() {
            let offset = (start / 8 + group) * k + word * 128;
            stripe[offset..offset + 128].copy_from_slice(run);
        }
    }
}
/// Geometry derived from operation counts and real gate builders, before CSR/CSC allocation.
#[derive(Debug)]
pub struct TableGeometry {
    pub kind: OpKind,
    pub operations: usize,
    pub pack: usize,
    pub rows: usize,
    pub useful_bits: usize,
    pub width: usize,
    pub ports: usize,
}
#[derive(Debug)]
pub struct Geometry {
    pub tables: Vec<TableGeometry>,
    pub width_sum: usize,
    pub capacity: usize,
    pub padded_bits: usize,
    pub dense_words: usize,
    pub committed_words: usize,
    pub copy_cells: usize,
    pub copy_classes: usize,
    pub wired_cells: usize,
}
impl Geometry {
    pub fn for_trace(trace: &Trace) -> Self {
        let mut counts = HashMap::new();
        for op in &trace.ops {
            let kind = if op.kind == OpKind::InverseFq {
                OpKind::Field(FieldModulus::Base, Kind::Mul)
            } else {
                op.kind
            };
            *counts.entry(kind).or_insert(0usize) += 1;
            if kind == OpKind::Blake3 {
                *counts.entry(OpKind::Bridge).or_insert(0) += 11;
            }
        }
        let capacity = counts
            .get(&OpKind::Field(FieldModulus::Base, Kind::Mul))
            .copied()
            .unwrap_or(16)
            .max(16)
            .max(counts.get(&OpKind::Fp2Mul).copied().unwrap_or(0))
            .max(counts.get(&OpKind::Blake3).copied().unwrap_or(0))
            .checked_next_power_of_two()
            .expect("capacity overflow");
        let mut tables = Vec::new();
        let mut padded = 0usize;
        let mut dense_words = 0usize;
        let mut slots = 0usize;
        for (kind, count) in counts {
            let pack = count.div_ceil(capacity).next_power_of_two();
            let (base_useful, ports) = match kind {
                OpKind::Fp2Mul => (Fp2MulTable::geometry(), 24),
                OpKind::Fp2Nonresidue => (Fp2NonresidueTable::geometry(), 16),
                kind if kind.linear().is_some() => {
                    let (inputs, outputs) = kind.linear().unwrap();
                    (LinearTable::geometry(inputs, outputs), 4 * (inputs + outputs.len()))
                }
                OpKind::Select16 => (Select16Table::geometry(), Select16Table::PORTS),
                OpKind::Field(modulus, k) => {
                    (ArithmeticTable::geometry(k, modulus.limbs()) + 1024, 12)
                }
                OpKind::Word(k) => {
                    let t = WordTable::new(k);
                    (t.table.r1cs.useful_bits, t.inputs + t.outputs)
                }
                OpKind::Blake3 => (hash::USEFUL_BITS, 11),
                OpKind::Bridge => (385, 3),
                OpKind::WeightedMac => (ScalarTable::geometry(), 16),
                _ => unreachable!(),
            };
            let base_k = base_useful.next_power_of_two();
            let useful = (pack - 1)
                .checked_mul(base_k)
                .unwrap()
                .checked_add(base_useful)
                .unwrap();
            let k = base_k.checked_mul(pack).unwrap();
            let rows = count.div_ceil(pack);
            tables.push(TableGeometry { kind, operations: count, pack, rows,
                useful_bits: useful, width: k, ports });
            padded = padded.checked_add(k).unwrap();
            dense_words = dense_words
                .checked_add(rows.checked_mul(useful.div_ceil(128)).unwrap())
                .unwrap();
            slots = slots.checked_add(pack.checked_mul(ports).unwrap()).unwrap();
            println!(
                "GEOMETRY {kind:?} operations={count} pack={pack} rows={rows} useful={useful} k_log={} used_cols={}",
                k.ilog2(),
                useful.div_ceil(128)
            );
        }
        let padded_bits = padded
            .checked_next_power_of_two()
            .unwrap()
            .checked_mul(capacity)
            .unwrap();
        let publics = trace.public.len() + trace.values.iter().filter(|v| v.is_some()).count() + 2;
        slots = slots.checked_add(publics.div_ceil(capacity)).unwrap();
        let copy_cells = slots
            .checked_next_power_of_two()
            .unwrap()
            .checked_mul(capacity)
            .unwrap();
        let committed_words = dense_words
            .next_power_of_two()
            .max(1 << 15)
            .min(padded_bits / 128);
        let mut used = vec![false; trace.values.len()];
        for &i in &trace.public { used[i] = true; }
        for (i, value) in trace.values.iter().enumerate() {
            if value.is_some() { used[i] = true; }
        }
        for op in &trace.ops {
            for &i in op.inputs.iter().chain(&op.outputs) { used[i] = true; }
        }
        let bridge_classes = tables.iter().filter(|t| t.kind == OpKind::Bridge)
            .map(|t| t.operations).sum::<usize>();
        let isolated_lanes = tables.iter().map(|t| (t.rows * t.pack - t.operations) * t.ports).sum::<usize>();
        let copy_classes = used.into_iter().filter(|&v| v).count() + 2 + bridge_classes + isolated_lanes;
        let wired_cells = tables.iter().map(|t| t.rows * t.pack * t.ports).sum::<usize>() + publics;
        let geometry = Self {
            tables,
            width_sum: padded,
            capacity,
            padded_bits,
            dense_words,
            committed_words,
            copy_cells,
            copy_classes,
            wired_cells,
        };
        println!(
            "EARLY_GEOMETRY {geometry:?} dense_m={}",
            committed_words.ilog2() + 7
        );
        geometry
    }
}

pub struct ProductionTiming {
    pub prepare_ns: u128,
    pub pack_ns: u128,
    pub prove_ns: u128,
}

pub struct CompiledTrace {
    trace: Trace,
    templates: Vec<Template>,
    pub registry: Registry,
    pub circuit: Circuit,
    pub counts: Vec<usize>,
    pub params: PcsParams,
    fixed: Vec<u64>,
}
impl CompiledTrace {
    pub fn new(mut trace: Trace) -> Self {
        let geometry = Geometry::for_trace(&trace);
        // Sparse templates, registry clones, CSC indices and copy-class construction.
        let setup_bound = (6u64 << 30) + (geometry.copy_cells as u64) * 64;
        let available = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
            s.lines().find_map(|line| {
                line.strip_prefix("MemAvailable:")
                    .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
                    .map(|v| v * 1024)
            })
        });
        if let Some(available) = available {
            assert!(
                available >= setup_bound + (8u64 << 30),
                "insufficient memory before CSR/CSC construction"
            );
        }
        let mut bridges = HashMap::new();
        let original_ops = trace.ops.len();
        for i in 0..original_ops {
            if trace.ops[i].kind != OpKind::Blake3 {
                continue;
            }
            let words = trace.ops[i]
                .inputs
                .iter()
                .chain(&trace.ops[i].outputs)
                .copied()
                .collect::<Vec<_>>();
            for (port, pair) in words.chunks_exact(2).enumerate() {
                let index = trace.ops.len();
                bridges.insert(index, (i, port));
                trace.ops.push(crate::trace::Operation {
                    kind: OpKind::Bridge,
                    inputs: pair.to_vec(),
                    outputs: vec![],
                });
            }
        }
        let one = trace.values.len();
        trace.values.push(Some(1));
        let zero = trace.values.len();
        trace.values.push(Some(0));
        let mut groups: Vec<(OpKind, Vec<usize>)> = Vec::new();
        let mut positions = HashMap::new();
        for (i, op) in trace.ops.iter().enumerate() {
            let kind = if op.kind == OpKind::InverseFq {
                OpKind::Field(FieldModulus::Base, Kind::Mul)
            } else {
                op.kind
            };
            let index = *positions.entry(kind).or_insert_with(|| {
                groups.push((kind, Vec::new()));
                groups.len() - 1
            });
            groups[index].1.push(i);
        }
        let capacity = groups
            .iter()
            .find(|(k, _)| *k == OpKind::Field(FieldModulus::Base, Kind::Mul))
            .map(|(_, v)| v.len())
            .unwrap_or(16)
            .max(16)
            .next_power_of_two();
        let capacity = capacity.max(
            groups
                .iter()
                .find(|(k, _)| *k == OpKind::Blake3)
                .map_or(0, |(_, v)| v.len().next_power_of_two()),
        );
        let capacity = capacity.max(groups.iter().find(|(k,_)| *k == OpKind::Fp2Mul)
            .map_or(0, |(_,v)| v.len().next_power_of_two()));
        let nu = capacity.ilog2() as usize;
        let mut templates = groups
            .into_iter()
            .map(|(k, v)| Template::new(k, v, capacity))
            .collect::<Vec<_>>();
        templates.sort_by_key(|t| std::cmp::Reverse(t.table.r1cs.k_log));
        let registry = Registry::new(
            templates
                .iter()
                .map(|t| TableType::from_block_r1cs(&t.table.r1cs).with_io_schema(t.io()))
                .collect(),
            nu,
        );
        let counts = templates
            .iter()
            .map(|t| t.operations.len().div_ceil(t.pack))
            .collect::<Vec<_>>();
        let mut publics = trace
            .public
            .iter()
            .map(|&wire| (wire, None))
            .collect::<Vec<_>>();
        publics.extend(
            trace
                .values
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| v.map(|v| (i, Some(F128::new(v, 0))))),
        );
        let cells = CellSpace::new(&registry, publics.len());
        let mut wires = vec![Vec::new(); trace.values.len()];
        let mut slot = 0;
        let mut locations = HashMap::new();
        for (ty, t) in templates.iter().enumerate() {
            for (j, &i) in t.operations.iter().enumerate() {
                locations.insert(i, (slot + (j % t.pack) * t.ports.len(), j / t.pack));
                let op = &trace.ops[i];
                if op.kind == OpKind::Blake3 {
                    continue;
                }
                let ids = if op.kind == OpKind::InverseFq {
                    op.inputs
                        .iter()
                        .chain(&op.outputs)
                        .copied()
                        .chain([one, zero, zero, zero])
                        .collect::<Vec<_>>()
                } else {
                    op.inputs
                        .iter()
                        .chain(&op.outputs)
                        .copied()
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    ids.len(),
                    t.ports.len() - usize::from(op.kind == OpKind::Bridge)
                );
                for (p, id) in ids.into_iter().enumerate() {
                    wires[id].push(Cell {
                        slot: slot + (j % t.pack) * t.ports.len() + p,
                        row: j / t.pack,
                    });
                }
            }
            // Unused lanes in the last live row still have constrained, isolated IO cells.
            for j in t.operations.len()..counts[ty] * t.pack {
                for p in 0..t.ports.len() {
                    wires.push(vec![Cell {
                        slot: slot + (j % t.pack) * t.ports.len() + p,
                        row: j / t.pack,
                    }]);
                }
            }
            slot += t.pack * t.ports.len();
        }
        for (bridge, (compression, port)) in bridges {
            let (bridge_slot, bridge_row) = locations[&bridge];
            let (hash_slot, hash_row) = locations[&compression];
            wires.push(vec![
                Cell {
                    slot: bridge_slot + 2,
                    row: bridge_row,
                },
                Cell {
                    slot: hash_slot + port,
                    row: hash_row,
                },
            ]);
        }
        assert_eq!(slot, cells.num_gate_slots());
        for (i, &(wire, _)) in publics.iter().enumerate() {
            wires[wire].push(Cell {
                slot: slot + (i >> nu),
                row: i % capacity,
            });
        }
        let fixed = publics[trace.public.len()..]
            .iter()
            .map(|(_, v)| v.unwrap().lo)
            .collect();
        let circuit = Circuit::new_with_fixed_public(
            &registry,
            counts.clone(),
            publics.into_iter().map(|(_, v)| v).collect(),
            wires.into_iter().filter(|v| !v.is_empty()).collect(),
        )
        .unwrap()
        .with_unwired_pruned()
        .with_public_columns_opened()
        .with_live_slots_packed();
        let union = UnionInstance::new(&registry, counts.clone());
        assert_eq!(union.dense_words(), geometry.dense_words);
        assert_eq!(union.committed_words(), geometry.committed_words);
        assert_eq!(1usize << circuit.cells().mu(), geometry.copy_cells);
        assert_eq!(circuit.wires().len(), geometry.copy_classes);
        assert_eq!(circuit.wires().iter().map(Vec::len).sum::<usize>(), geometry.wired_cells);
        let m = union.dense_m();
        let params = PcsParams {
            m,
            log_inv_rate: 1,
            log_batch_size: 6,
            // NOTE: `FastAffine` is certified at 128-bit security for `m = 24..=44` (including
            // `m = 37`) via upstream `scripts/affine_fold_params.py` Lemma 3.1; per
            // `docs/affine-fold-f128.tex`, Lemma 2 (subfield challenges) and combined
            // agreement-loss + OOD list-reduction accounting remain draft/open formalization items.
            profile: if m >= 24 {
                LigeritoProfile::FastAffine
            } else {
                LigeritoProfile::Fast
            },
            num_lanes: union.commit_lanes(6),
            merkle_hash: Default::default(),
        };
        println!(
            "SHAPE ops={} values={} nu={nu} m={} tables={} cells={} dense_bytes={}",
            trace.ops.len(),
            trace.values.len(),
            params.m,
            templates.len(),
            1usize << circuit.cells().mu(),
            1usize << (params.m - 3)
        );
        for (t, count) in templates.iter().zip(&counts) {
            t.table.r1cs.csc_lincheck_circuit();
            println!(
                "TABLE {:?} operations={} pack={} rows={count} useful={} k_log={} nonzeros={}",
                t.kind,
                t.operations.len(),
                t.pack,
                t.table.r1cs.useful_bits,
                t.table.r1cs.k_log,
                [&t.table.r1cs.a_0, &t.table.r1cs.b_0, &t.table.r1cs.c_0]
                    .iter()
                    .map(|m| m.rows.iter().map(Vec::len).sum::<usize>())
                    .sum::<usize>()
            );
        }
        Self {
            trace,
            templates,
            registry,
            circuit,
            counts,
            params,
            fixed,
        }
    }
    fn expanded_witness(&self, w: &WitnessFiller) -> WitnessFiller {
        let mut w = w.clone();
        w.extend([1, 0]);
        w
    }
    pub fn populate_witness(&self, populate: impl FnOnce(&mut WitnessFiller)) -> WitnessFiller {
        let mut w = self.trace.new_witness_filler();
        populate(&mut w);
        self.trace.populate_wire_witness(&mut w);
        w.truncate(w.len() - 2);
        w
    }
    pub fn check(&self, w: &WitnessFiller) -> bool {
        // The caller's witness excludes the appended fixed one/zero words.
        if w.len() + 2 != self.trace.values.len() {
            return false;
        }
        let w = self.expanded_witness(w);
        if self
            .trace
            .values
            .iter()
            .zip(&w)
            .any(|(c, &v)| c.is_some_and(|c| c != v))
        {
            return false;
        }
        self.templates.iter().all(|t| {
            (0..t.operations.len().div_ceil(t.pack))
                .all(|row| t.table.satisfies(&t.row(&self.trace, &w, row)))
        })
    }
    fn public(&self, variable: &[u64]) -> Vec<F128> {
        variable
            .iter()
            .chain(&self.fixed)
            .map(|&v| F128::new(v, 0))
            .collect()
    }
    pub fn prove(&self, w: &WitnessFiller) -> Vec<u8> {
        self.prove_with_timings(w).0
    }
    pub fn prove_with_timings(&self, w: &WitnessFiller) -> (Vec<u8>, ProductionTiming) {
        assert!(
            std::env::var_os("FLOCK_NO_GRIND").is_none(),
            "strict production grinding required"
        );
        self.params
            .ligerito_prover_config()
            .expect("strict registered Fast geometry");
        let prepare = Instant::now();
        let variable = self.trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let public = self.public(&variable);
        let w = self.expanded_witness(w);
        let union = UnionInstance::new(&self.registry, self.counts.clone());
        let nu = self.registry.nu();
        let witness_span: Mutex<(Option<Instant>, Option<Instant>)> = Mutex::new((None, None));
        let inputs = self
            .templates
            .iter()
            .map(|t| {
                let w = &w;
                let witness_span = &witness_span;
                UnionSlotProverInput::in_place(
                    move |dst| {
                        let start = Instant::now();
                        t.fill_without_stripe(&self.trace, w, nu, dst);
                        let end = Instant::now();
                        let mut span = witness_span.lock().unwrap();
                        span.0 = Some(span.0.map_or(start, |v| v.min(start)));
                        span.1 = Some(span.1.map_or(end, |v| v.max(end)));
                        eprintln!("WITNESS {:?} {:?}", t.kind, end - start);
                        Vec::new()
                    },
                    t.table.r1cs.csc_lincheck_circuit(),
                )
            })
            .collect();
        let prepare = prepare.elapsed();
        let start = Instant::now();
        let (proof, commitment, _) = prove_fast_ligerito_union_circuit(
            &union,
            &self.circuit,
            &public,
            &self.params,
            inputs,
            vec![],
            &mut FsChallenger::new(DOMAIN),
        );
        let bytes = bincode::serialize(&(proof, commitment)).unwrap();
        let total = start.elapsed();
        let span = witness_span.into_inner().unwrap();
        let pack = span.1.unwrap() - span.0.unwrap();
        println!(
            "WITNESS_PREP {prepare:?} WITNESS_PACK {pack:?} PROVE {:?} TOTAL {total:?} bytes={}",
            total.saturating_sub(pack),
            bytes.len()
        );
        (
            bytes,
            ProductionTiming {
                prepare_ns: prepare.as_nanos(),
                pack_ns: pack.as_nanos(),
                prove_ns: total.saturating_sub(pack).as_nanos(),
            },
        )
    }
    pub fn verify(&self, bytes: &[u8], public: &[u64]) -> bool {
        if public.len() != self.trace.public.len() {
            return false;
        }
        let start = Instant::now();
        let Ok((proof, commitment)) =
            bincode::deserialize::<(R1csProofCircuitMerged, Commitment)>(bytes)
        else {
            return false;
        };
        let union = UnionInstance::new(&self.registry, self.counts.clone());
        let circuits = self
            .templates
            .iter()
            .map(|t| {
                t.table.r1cs.csc_lincheck_circuit() as &dyn flock_core::lincheck::LincheckCircuit
            })
            .collect::<Vec<_>>();
        let ok = verify_ligerito_union_circuit(
            &union,
            &self.circuit,
            &self.public(public),
            &circuits,
            &commitment,
            &proof,
            &self.params,
            &mut FsChallenger::new(DOMAIN),
        )
        .is_ok();
        println!("VERIFY {:?} accepted={ok}", start.elapsed());
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BASE_MODULUS;
    use crate::trace::{BigUint, CircuitBuilder, PrimeField};
    // Read the original admission's premise RHS; never emit arithmetic to find it.
    fn gt_checked_frobenius2_wire(trace: &Trace, raw: &crate::extension::Fp12) -> usize {
        use crate::extension::Element;
        let raw = raw.wires();
        assert_eq!(raw.len(), 48);
        assert_eq!(raw.iter().collect::<std::collections::HashSet<_>>().len(), 48);
        assert!(trace.ops.iter().all(|op| op.outputs.iter().all(|w| !raw.contains(w))));
        let equalities = trace.ops.iter().enumerate()
            .filter(|(_, op)| op.kind == OpKind::Word(WordKind::AssertEq))
            .take(97).map(|(i, _)| i).collect::<Vec<_>>();
        assert_eq!(equalities.len(), 97, "nonzero + premise48 + terminal48");
        for block in [&equalities[1..49], &equalities[49..97]] {
            assert!(block.windows(2).all(|pair| pair[1] == pair[0] + 1));
        }
        // Fp12 wire order: c0.c0 (8), c0.c1 (8), ... . Gt::checked
        // asserts frobenius(4)*raw == frobenius(2), with RHS in input[1].
        let outputs = equalities[9..17].iter()
            .map(|&i| trace.ops[i].inputs[1]).collect::<Vec<_>>();
        let producers = trace.ops.iter().enumerate()
            .filter(|(_, op)| op.outputs.contains(&outputs[0])).collect::<Vec<_>>();
        assert_eq!(producers.len(), 1, "original Frobenius producer unique");
        let (producer, op) = producers[0];
        assert!(producer < equalities[1]);
        assert_eq!(op.kind, OpKind::Fp2Mul);
        assert_eq!(op.outputs, outputs, "all eight original premise RHS wires");
        assert_eq!(&op.inputs[..8], &raw[8..16], "even Frobenius keeps raw Fp2 inputs");
        outputs[0]
    }

    // This prefix is emitted by production admission, before any scalar pow.
    fn gt_checked_attack_trace() -> (Trace, crate::extension::Fp12, usize) {
        use crate::extension::{Context, Element, Fp12};
        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let raw = Fp12::input(&ctx);
        crate::snarkpack::target::Gt::checked(&ctx, &raw);
        let trace = b.build();
        let frobenius2_wire = gt_checked_frobenius2_wire(&trace, &raw);
        assert!(trace.ops[trace.ops.len() - 48..].iter()
            .all(|op| op.kind == OpKind::Word(WordKind::AssertEq)),
            "original checked boundary ends with terminal48");
        (trace, raw, frobenius2_wire)
    }

    fn gt_retained_producer_attacks(trace: &Trace, valid: &WitnessFiller) {
        use crate::extension::Element;
        let (checked, raw, frobenius2_wire) = gt_checked_attack_trace();
        let boundary = checked.ops.len();
        for (a, b) in checked.ops.iter().zip(&trace.ops) {
            assert_eq!((a.kind, &a.inputs, &a.outputs), (b.kind, &b.inputs, &b.outputs));
        }
        assert!(trace.ops.len() >= boundary);
        let equalities = checked.ops.iter().enumerate()
            .filter(|(_, op)| op.kind == OpKind::Word(WordKind::AssertEq))
            .map(|(i, _)| i).collect::<Vec<_>>();
        assert_eq!(equalities.len(), 97, "nonzero + premise48 + terminal48");
        for &equality in &equalities {
            let local = Template::new(checked.ops[equality].kind, vec![equality], 1);
            assert!(local.table.satisfies(&local.row(trace, valid, 0)), "honest checked equality");
        }
        let premise_end = equalities[48] + 1;
        let short = (premise_end..boundary - 48)
            .find(|&i| checked.ops[i].kind == OpKind::Fp2Mul).unwrap();
        // First Granger-Scott pair multiplies raw c0.c0 by raw c1.c1.
        let raw_wires = raw.wires();
        assert_eq!(&checked.ops[short].inputs[..8], &raw_wires[..8]);
        assert_eq!(&checked.ops[short].inputs[8..], &raw_wires[32..40]);
        let final_wire = checked.ops[boundary - 48].inputs[0];
        for (label, wire) in [
            ("frobenius2", frobenius2_wire),
            ("short_chain_square", checked.ops[short].outputs[0]),
            ("final_product", final_wire),
        ] {
            let producer = checked.ops.iter().position(|op| op.outputs.contains(&wire)).unwrap();
            assert!(producer < boundary - 48);
            if label == "short_chain_square" { assert!(producer >= premise_end); }
            let local = Template::new(trace.ops[producer].kind, vec![producer], 1);
            assert!(local.table.satisfies(&local.row(trace, valid, 0)), "honest producer {label}");
            let mut forged = valid.clone();
            forged[wire] ^= 1;
            let retained = forged[wire];
            let suffix = Trace { values: vec![], public: vec![], ops: trace.ops[producer + 1..].to_vec() };
            suffix.populate_wire_witness(&mut forged);
            assert_eq!(forged[wire], retained, "forgery retained {label}");
            assert!(!local.table.satisfies(&local.row(trace, &forged, 0)), "producer rejects {label}");
            let consumer = checked.ops.iter().enumerate().skip(producer + 1)
                .find(|(_, op)| (matches!(op.kind, OpKind::Field(_, _) | OpKind::Fp2Mul | OpKind::Fp2Nonresidue)
                    || op.kind.linear().is_some()) && op.inputs.contains(&wire))
                .map(|(i, _)| i);
            if let Some(consumer) = consumer {
                let local = Template::new(trace.ops[consumer].kind, vec![consumer], 1);
                assert!(local.table.satisfies(&local.row(trace, &forged, 0)), "rehinted consumer {label}");
            } else {
                assert_eq!(label, "final_product");
                let equality = boundary - 48;
                let local = Template::new(trace.ops[equality].kind, vec![equality], 1);
                assert!(!local.table.satisfies(&local.row(trace, &forged, 0)), "terminal rejects forged product");
            }
            println!("GT_RETAINED_ATTACK label={label} checked_boundary={boundary} producer={producer} wire={wire} producer_kind={:?} consumer={consumer:?} consumer_kind={:?} terminal_equality={} retained=true producer_reject=true rehinted_logic=true", checked.ops[producer].kind, consumer.map(|i| checked.ops[i].kind), boundary - 48);
        }
    }

    #[test]
    fn gt_checked_retained_producer_attacks() {
        use crate::extension::Element;
        use ark_bn254::{Bn254, G1Affine, G2Affine};
        use ark_ec::{AffineRepr, pairing::Pairing};
        let (trace, raw, _) = gt_checked_attack_trace();
        let mut w = trace.new_witness_filler();
        raw.populate(&mut w, Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0);
        trace.populate_wire_witness(&mut w);
        gt_retained_producer_attacks(&trace, &w);
    }

    fn gt_primitive_circuit() -> (
        CompiledTrace,
        crate::extension::Fp12,
        BigUint,
        crate::extension::Fp12,
        usize,
    ) {
        use crate::extension::{Context, Element, Fp12};
        use crate::snarkpack::target::Gt;
        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let raw = Fp12::input(&ctx);
        let gt = Gt::checked(&ctx, &raw);
        let scalar = BigUint::new_inout(&b, 4);
        let output = gt.pow(&ctx, &scalar);
        let expected = Fp12::input(&ctx);
        output.value().assert_equal(&ctx, &expected);
        let trace = b.build();
        let frobenius2_wire = gt_checked_frobenius2_wire(&trace, &raw);
        let geometry = Geometry::for_trace(&trace);
        let packed = geometry.padded_bits as u64 / 8;
        // Conservative stage envelope: 24 padded-domain buffers, 32 dense-domain
        // F128 buffers, 64 F128 copy-domain buffers, and 8 GiB setup/worker allowance.
        // Add 20% allocator margin and keep 8 GiB host reserve before any matrices.
        let variable = 24 * packed
            + 512 * geometry.committed_words as u64
            + 1024 * geometry.copy_cells as u64
            + (8u64 << 30);
        let required = variable * 6 / 5 + (8u64 << 30);
        let available = std::fs::read_to_string("/proc/meminfo")
            .unwrap()
            .lines()
            .find_map(|l| {
                l.strip_prefix("MemAvailable:")
                    .map(|v| v.split_whitespace().next().unwrap().parse::<u64>().unwrap() * 1024)
            })
            .unwrap();
        println!(
            "GT_PRIMITIVE_PREFLIGHT variable_upper={variable} required={required} available={available}"
        );
        assert!(available >= required, "primitive resource reserve");
        let c = CompiledTrace::new(trace);
        (c, raw, scalar, expected, frobenius2_wire)
    }

    #[test]
    #[ignore = "guarded complete GT primitive proof; shared lock required"]
    fn gt_registered_primitive_proof() {
        use crate::extension::Element;
        use ark_bn254::{Bn254, Fr, G1Affine, G2Affine};
        use ark_ec::{AffineRepr, pairing::Pairing};
        use ark_ff::{AdditiveGroup, Field, PrimeField as NativePrime};
        let (c, raw, scalar, expected, frobenius2_wire) = gt_primitive_circuit();
        let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let exponent = -Fr::from(1u64);
        let populate = |w: &mut WitnessFiller, value| {
            raw.populate(w, value);
            scalar.populate_limbs(w, &exponent.into_bigint().0);
            expected.populate(w, prime.pow(exponent.into_bigint()));
        };
        let w = c.populate_witness(|w| populate(w, prime));
        let public = c.trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let changed = c.populate_witness(|w| populate(w, prime * prime));
        let changed = c.expanded_witness(&changed);
        let nu = c.registry.nu();
        let mut slots = Vec::new();
        let mut cursor = 0;
        for t in &c.templates {
            slots.push(cursor);
            cursor += t.io().len();
        }
        let producer = c.trace.ops.iter().position(|op| op.outputs.contains(&frobenius2_wire)).unwrap();
        let ty = c.templates.iter().position(|t| t.operations.contains(&producer)).unwrap();
        let t = &c.templates[ty];
        let target_row = t.operations.iter().position(|&i| i == producer).unwrap() / t.pack;
        let original = t.row(&c.trace, &expanded, target_row);
        gt_retained_producer_attacks(&c.trace, &expanded);
        let mut bad = original.clone();
        bad[t.ports[0] * 128] ^= true;
        assert!(
            !t.table.satisfies(&bad),
            "changed raw row port with stale hints"
        );
        let bad = t.row(&c.trace, &changed, target_row);
        assert!(t.table.satisfies(&bad), "fresh local hints");
        let read = |z: &[bool], port: &IoWord| {
            let bits = &z[port.word_col * 128..port.word_col * 128 + 128];
            F128::new(
                (0..64).fold(0, |v, i| v | ((bits[i] as u64) << i)),
                (0..64).fold(0, |v, i| v | ((bits[64 + i] as u64) << i)),
            )
        };
        let mut broken = false;
        for (p, port) in t.io().iter().enumerate() {
            let cell = ((slots[ty] + p) << nu) + target_row;
            if read(&bad, port) == read(&original, port) {
                continue;
            }
            for class in c
                .circuit
                .wires()
                .iter()
                .filter(|class| class.contains(&cell))
            {
                for &other in class {
                    let other_slot = other >> nu;
                    let row = other % (1 << nu);
                    if other_slot >= cursor {
                        continue;
                    }
                    let j = slots
                        .iter()
                        .rposition(|&start| start <= other_slot)
                        .unwrap();
                    if j == ty && row == target_row {
                        continue;
                    }
                    let neighbor = c.templates[j].row(&c.trace, &expanded, row);
                    assert!(c.templates[j].table.satisfies(&neighbor));
                    let honest = read(&neighbor, &c.templates[j].io()[other_slot - slots[j]]);
                    assert_eq!(honest, read(&original, port));
                    assert_ne!(honest, read(&bad, port));
                    broken = true;
                    break;
                }
                if broken {
                    break;
                }
            }
            if broken {
                break;
            }
        }
        assert!(broken, "registered copy edge detects locally rehinted row");
        // One compiled circuit; independently computed public native powers.
        let root = c.circuit.digest();
        for (label, base, exponent) in [
            ("identity_zero", ark_bn254::Fq12::ONE, Fr::ZERO),
            ("prime_one", prime, Fr::ONE),
            ("inverse_r_minus_one", prime.inverse().unwrap(), -Fr::ONE),
            ("product_bit253", prime * prime, Fr::from(2u64).pow([253])),
            ("varied_one", prime.pow([0x13579bdf2468ace0, 0xfedcba9876543210]), Fr::ONE),
        ] {
            let witness = c.populate_witness(|w| {
                raw.populate(w, base);
                scalar.populate_limbs(w, &exponent.into_bigint().0);
                expected.populate(w, base.pow(exponent.into_bigint()));
            });
            let public = c.trace.public.iter().map(|&i| witness[i]).collect::<Vec<_>>();
            let proof = c.prove(&witness);
            assert!(c.verify(&proof, &public), "native positive {label}");
            assert_eq!(c.circuit.digest(), root);
            println!("GT_POSITIVE_PROOF case={label} accepted=true same_root=true public_words={}", public.len());
        }
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        gt_wrong_context_rejections(&c, &proof, &public);
        for i in 0..public.len() {
            let mut bad = public.clone();
            bad[i] ^= 1;
            assert!(!c.verify(&proof, &bad));
        }
        assert!(!c.verify(&proof, &public[..99]));
        let mut extra = public.clone();
        extra.push(0);
        assert!(!c.verify(&proof, &extra));
        let mut corrupt = proof.clone();
        let i = corrupt.len() / 2;
        corrupt[i] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        if let Some(dir) = std::env::var_os("SNARKPACK_PRIMITIVE_ARTIFACT_DIR") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::write(dir.join("gt-primitive-proof.bin"), &proof).unwrap();
            std::fs::write(dir.join("gt-primitive-root.bin"), c.circuit.digest()).unwrap();
            std::fs::write(
                dir.join("gt-primitive-public.json"),
                serde_json::to_vec(&public).unwrap(),
            )
            .unwrap();
        }
        println!(
            "GT_PRIMITIVE_PROOF bytes={} public_words={} copy_classes={} rehint_attack=true",
            proof.len(),
            public.len(),
            c.circuit.wires().len()
        );
    }

    fn gt_wrong_context_rejections(c: &CompiledTrace, proof: &[u8], public: &[u64]) {
        let j = (1..public.len()).find(|&j| public[j] != public[0]).unwrap();
        let mut reordered = public.to_vec();
        reordered.swap(0, j);
        assert_ne!(reordered, public);
        assert!(!c.verify(proof, &reordered), "reordered distinct public words");
        // Duplicate an existing equality: preserve every original constraint.
        // Recompile the real registered backend with a different circuit shape.
        let mut trace = Trace {
            values: c.trace.values[..c.trace.values.len() - 2].to_vec(),
            public: c.trace.public.clone(),
            ops: c.trace.ops.clone(),
        };
        let equality = trace.ops.iter().find(|op| op.kind == OpKind::Word(WordKind::AssertEq)).unwrap().clone();
        trace.ops.push(equality);
        let wrong = CompiledTrace::new(trace);
        assert_eq!(wrong.trace.public, c.trace.public);
        assert_ne!(wrong.circuit.digest(), c.circuit.digest());
        assert!(!wrong.verify(proof, public), "proof bound to circuit root");
        println!("GT_CONTEXT reordered_distinct_reject=true strengthened_shape_root_reject=true");
    }

    #[test]
    #[ignore = "saved GT primitive root replay; shared lock and artifact directory required"]
    fn gt_primitive_saved_root_reload() {
        let dir = std::path::PathBuf::from(
            std::env::var_os("SNARKPACK_PRIMITIVE_ARTIFACT_DIR").expect("artifact directory"),
        );
        let proof = std::fs::read(dir.join("gt-primitive-proof.bin")).unwrap();
        let public: Vec<u64> =
            serde_json::from_slice(&std::fs::read(dir.join("gt-primitive-public.json")).unwrap())
                .unwrap();
        let (c, _, _, _, _) = gt_primitive_circuit();
        let saved_root = std::fs::read(dir.join("gt-primitive-root.bin")).unwrap();
        assert_eq!(saved_root.as_slice(), c.circuit.digest().as_slice(), "saved root identity");
        assert!(c.verify(&proof, &public));
        gt_wrong_context_rejections(&c, &proof, &public);
        println!("GT_SAVED_ROOT identity_match=true");
        for i in 0..public.len() {
            let mut bad = public.clone();
            bad[i] ^= 1;
            assert!(!c.verify(&proof, &bad));
        }
        assert!(!c.verify(&proof, &public[..public.len() - 1]));
        let mut extra = public.clone();
        extra.push(0);
        assert!(!c.verify(&proof, &extra));
        let mut corrupt = proof.clone();
        let i = corrupt.len() / 2;
        corrupt[i] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        println!(
            "GT_PRIMITIVE_RELOAD accepted=1 allword_rejections={} short=1 extra=1 corrupt=1",
            public.len()
        );
    }

    #[test]
    fn gt_frobenius_same_raw_registered_attacks() {
        use crate::extension::{Context, Element, Fp12};
        use ark_bn254::{Fq, Fq2, Fq6, Fq12};
        use ark_ff::{Field, AdditiveGroup};
        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let x = Fp12::input(&ctx);
        let y = Fp12::input(&ctx);
        let fx = x.frobenius(&ctx, 2);
        let fy = y.frobenius(&ctx, 2);
        assert_ne!(fx.wires(), fy.wires(), "equal-valued distinct inputs retain distinct wires");
        fx.assert_equal(&ctx, &fy);
        let square = crate::pairing::cyclotomic_square(&ctx, &x);
        let c = CompiledTrace::new(b.build());
        let q = |a, b| Fq2::new(Fq::from(a), Fq::from(b));
        let a = Fq12::new(Fq6::new(q(2u64, 3), q(5, 7), q(11, 13)),
            Fq6::new(q(17, 19), q(23, 29), q(31, 37)));
        let unitary = a.frobenius_map(6) * a.inverse().unwrap();
        let value = unitary.frobenius_map(2) * unitary;
        let w = c.populate_witness(|w| { x.populate(w, value); y.populate(w, value); });
        assert_eq!(square.read(&w), value.square());
        assert_eq!(fx.read(&w), fy.read(&w));
        let public = c.trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let mut rows = c.templates.iter().map(|t| {
            (0..t.operations.len().div_ceil(t.pack)).map(|r| t.row(&c.trace, &expanded, r)).collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &public));
        let wire = fx.c0.c1.c0.wires()[0];
        let producer = c.trace.ops.iter().position(|op| op.outputs.contains(&wire)).unwrap();
        let ty = c.templates.iter().position(|t| t.operations.contains(&producer)).unwrap();
        let t = &c.templates[ty];
        let row = t.operations.iter().position(|&i| i == producer).unwrap() / t.pack;
        let original = rows[ty][row].clone();
        let changed = c.populate_witness(|w| { x.populate(w, value.square()); y.populate(w, value); });
        rows[ty][row] = t.row(&c.trace, &c.expanded_witness(&changed), row);
        assert!(t.table.satisfies(&rows[ty][row]), "transplanted Frobenius row locally valid");
        assert!(!wiring_ok(&c, &rows, &public), "same-raw registered copy rejects transplant");
        rows[ty][row] = original.clone();
        rows[ty][row][t.ports[0] * 128 + 64] = true;
        assert!(!t.table.satisfies(&rows[ty][row]), "high half bound");
        rows[ty][row] = original;
        rows[ty][row][t.table.one] = false;
        assert!(!t.table.satisfies(&rows[ty][row]), "constant one bound");
        assert_ne!(value, Fq12::ZERO);
        println!("GT_SAME_RAW equal_distinct=true transplant_reject=true high_half_reject=true constant_reject=true cyclotomic_square_native=true");
    }

    #[test]
    fn fp2_square_registered_copy_and_primitive_proof() {
        use crate::extension::{Context, Element, Fp2};
        use ark_bn254::{Fq, Fq2};
        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let x = Fp2::input(&ctx);
        let square = x.square(&ctx);
        let c = CompiledTrace::new(b.build());
        let w = c.populate_witness(|w| x.populate(w, Fq2::new(Fq::from(3u64), Fq::from(5u64))));
        assert_eq!(
            square.read(&w),
            Fq2::new(Fq::from(3u64), Fq::from(5u64)) * Fq2::new(Fq::from(3u64), Fq::from(5u64))
        );
        let public = c.trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let mut rows = c
            .templates
            .iter()
            .map(|t| {
                (0..t.operations.len().div_ceil(t.pack))
                    .map(|r| t.row(&c.trace, &expanded, r))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &public));
        let changed =
            c.populate_witness(|w| x.populate(w, Fq2::new(Fq::from(7u64), Fq::from(5u64))));
        let changed = c.expanded_witness(&changed);
        let i = c
            .templates
            .iter()
            .position(|t| t.kind == OpKind::Field(FieldModulus::Base, Kind::Mul))
            .unwrap();
        rows[i][0] = c.templates[i].row(&c.trace, &changed, 0);
        assert!(c.templates[i].table.satisfies(&rows[i][0]));
        assert!(!wiring_ok(&c, &rows, &public));
        for t in &c.templates {
            compare_fill(t, &c.trace, &expanded, c.registry.nu());
        }
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        for i in 0..public.len() {
            let mut bad = public.clone();
            bad[i] ^= 1;
            assert!(!c.verify(&proof, &bad));
        }
        assert!(!c.verify(&proof, &public[..public.len() - 1]));
        let mut extra = public.clone();
        extra.push(0);
        assert!(!c.verify(&proof, &extra));
        let mut corrupt = proof.clone();
        let i = corrupt.len() / 2;
        corrupt[i] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        println!(
            "PRIMITIVE_FP2_PROOF bytes={} public_mutations={}",
            proof.len(),
            public.len()
        );
    }
    #[test]
    fn packed_fill_matches_matrices_without_scalar_rows() {
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, BASE_MODULUS);
        let mut inputs = Vec::new();
        for _ in 0..65 {
            let a = BigUint::new_witness(&builder, 4);
            let b = BigUint::new_witness(&builder, 4);
            field.add(&builder, &a, &b);
            inputs.push((a, b));
        }
        let trace = builder.build();
        let mut w = trace.new_witness_filler();
        for (i, (a, b)) in inputs.iter().enumerate() {
            a.populate_limbs(&mut w, &[u64::MAX - i as u64, i as u64, 0, 0]);
            b.populate_limbs(&mut w, &[i as u64, u64::MAX, 1, 0]);
        }
        trace.populate_wire_witness(&mut w);
        let operations = trace
            .ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| {
                (op.kind == OpKind::Field(FieldModulus::Base, Kind::Add)).then_some(i)
            })
            .collect();
        let t = Template::new(
            OpKind::Field(FieldModulus::Base, Kind::Add),
            operations,
            256,
        );
        for (nu, workers) in [(7, 2usize), (8, 1), (8, 2), (8, 3)] {
            t.task_rows.lock().unwrap().clear();
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| compare_fill(&t, &trace, &w, nu));
            let tasks = t.task_rows.lock().unwrap();
            assert_eq!(
                tasks.len(),
                workers,
                "production fill must partition live rows across available workers"
            );
            assert_eq!(tasks.iter().sum::<usize>(), 65);
            assert!(tasks.iter().all(|&rows| rows != 0));
        }
    }

    #[test]
    fn live_row_partition_uses_all_workers_on_sparse_capacity() {
        use crate::trace::Operation;
        let count = 2_048usize;
        let nu = 14usize; // 16,384 padded rows -> 12.5% live utilization
        let mut trace = Trace {
            values: vec![None; 2 * count],
            public: vec![],
            ops: vec![],
        };
        for i in 0..count {
            trace.ops.push(Operation {
                kind: OpKind::Word(WordKind::Not),
                inputs: vec![2 * i],
                outputs: vec![2 * i + 1],
            });
        }
        let mut w = (0..2 * count)
            .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15))
            .collect();
        trace.populate_wire_witness(&mut w);
        let t = Template::new(OpKind::Word(WordKind::Not), (0..count).collect(), 1 << nu);
        let k = t.table.r1cs.k();
        let mut z = vec![F128::new(u64::MAX, u64::MAX); (k / 128) << nu];
        let mut a = z.clone();
        let mut b = z.clone();
        t.task_rows.lock().unwrap().clear();
        let stripe = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap()
            .install(|| {
                t.fill(
                    &trace,
                    &w,
                    nu,
                    SlotWitnessDest {
                        z: &mut z,
                        a: &mut a,
                        b: &mut b,
                        elide_padding_writes: true,
                        dead_padding_unread: true,
                    },
                )
            });
        flock_core::scratch::give_u8(stripe);
        let tasks = t.task_rows.lock().unwrap();
        assert!(tasks.len() >= 8, "expected >= 8 live tasks on 8 threads, got {}", tasks.len());
        assert_eq!(tasks.iter().sum::<usize>(), count);
        assert!(tasks.iter().all(|&rows| rows > 0));
    }

    #[test]
    fn generic_padding_circuit_poison_identity_and_binding() {
        use flock_core::scratch::give_f128;
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, BASE_MODULUS);
        let input = BigUint::new_inout(&builder, 4);
        let seven = builder.add_constant_64(7);
        let factor = BigUint {
            limbs: vec![
                seven,
                builder.add_constant_64(0),
                builder.add_constant_64(0),
                builder.add_constant_64(0),
            ],
        };
        let mut value = input.clone();
        for _ in 0..49 {
            value = field.mul(&builder, &value, &factor);
        }
        field.add(&builder, &value, &input);
        let c = CompiledTrace::new(builder.build());
        let w = c.populate_witness(|w| input.populate_limbs(w, &[3, 0, 0, 0]));
        let expanded = c.expanded_witness(&w);
        let union = UnionInstance::new(&c.registry, c.counts.clone());
        let nu = c.registry.nu();
        assert_eq!(nu, 6);
        assert!(c.counts.contains(&49));
        assert!(!union.compaction_is_identity());
        let poison = F128::new(0xdeadbeefdeadbeef, 0x0123456789abcdef);
        let compact = |elide| {
            let mut z = vec![poison; union.packed_len()];
            let mut a = z.clone();
            let mut b = z.clone();
            for (t, dst) in c
                .templates
                .iter()
                .zip(union.slot_dests(&mut z, &mut a, &mut b, elide, true))
            {
                t.fill(&c.trace, &expanded, nu, dst);
            }
            union.compact_witness_unchecked(&z)
        };
        assert_eq!(compact(false), compact(true), "compacted Q identity");
        let public = c.public(&[3, 0, 0, 0]);
        let prove = |strict: bool, attack: usize| {
            let mut changed = expanded.clone();
            if attack == 1 {
                changed[input.limbs[0]] = 5;
            }
            if attack == 2 {
                changed[seven] = 8;
            }
            c.trace.populate_wire_witness(&mut changed);
            let slots = c
                .templates
                .iter()
                .map(|t| {
                    let changed = &changed;
                    let expanded = &expanded;
                    let trace = &c.trace;
                    UnionSlotProverInput::in_place(
                        move |dst| {
                            assert!(
                                dst.elide_padding_writes && dst.dead_padding_unread,
                                "fixture must exercise actual PooledDirty production mode"
                            );
                            for buf in [&mut *dst.z, &mut *dst.a, &mut *dst.b] {
                                buf.fill(poison);
                            }
                            let mut stripe = t.fill(
                                trace,
                                if attack == 2 { changed } else { expanded },
                                nu,
                                SlotWitnessDest {
                                    z: &mut *dst.z,
                                    a: &mut *dst.a,
                                    b: &mut *dst.b,
                                    elide_padding_writes: !strict,
                                    dead_padding_unread: true,
                                },
                            );
                            if t.kind == OpKind::Field(FieldModulus::Base, Kind::Mul) {
                                if attack == 1 {
                                    let row = t.row(trace, changed, 0);
                                    assert!(
                                        t.table.satisfies(&row),
                                        "copy attack stays locally valid"
                                    );
                                    let ar = t.table.r1cs.apply_a(&row);
                                    let br = t.table.r1cs.apply_b(&row);
                                    for (bits, dst) in [
                                        (&row, &mut *dst.z),
                                        (&ar, &mut *dst.a),
                                        (&br, &mut *dst.b),
                                    ] {
                                        for (col, chunk) in bits.chunks_exact(128).enumerate() {
                                            let lo = chunk[..64]
                                                .iter()
                                                .enumerate()
                                                .fold(0u64, |v, (i, b)| v | ((*b as u64) << i));
                                            let hi = chunk[64..]
                                                .iter()
                                                .enumerate()
                                                .fold(0u64, |v, (i, b)| v | ((*b as u64) << i));
                                            dst[col << nu] = F128::new(lo, hi);
                                        }
                                    }
                                    for (i, bit) in row.iter().enumerate() {
                                        stripe[i] = (stripe[i] & !1) | *bit as u8;
                                    }
                                }
                                if attack == 3 {
                                    dst.z[0].hi ^= 1;
                                    stripe[64] ^= 1;
                                }
                                if attack == 4 {
                                    let count = t.operations.len().div_ceil(t.pack);
                                    assert_eq!(count, 49);
                                    for buf in [&mut *dst.z, &mut *dst.a, &mut *dst.b] {
                                        buf[count] = poison;
                                    }
                                }
                                if attack == 5 {
                                    let bit = t.table.r1cs.useful_bits;
                                    assert_ne!(bit % 128, 0);
                                    let word = &mut dst.z[(bit / 128) << nu];
                                    if bit % 128 < 64 {
                                        word.lo ^= 1 << (bit % 64);
                                    } else {
                                        word.hi ^= 1 << (bit % 64);
                                    }
                                    stripe[bit] ^= 1;
                                }
                            }
                            stripe
                        },
                        t.table.r1cs.csc_lincheck_circuit(),
                    )
                })
                .collect();
            let (proof, commitment, _) = prove_fast_ligerito_union_circuit(
                &union,
                &c.circuit,
                &public,
                &c.params,
                slots,
                vec![],
                &mut FsChallenger::new(DOMAIN),
            );
            bincode::serialize(&(proof, commitment)).unwrap()
        };
        let strict = prove(true, 0);
        for _ in 0..6 {
            give_f128(vec![poison; union.packed_len()]);
        }
        let dirty = prove(false, 0);
        assert_eq!(strict, dirty, "proof AND commitment bytes must match");
        assert!(c.verify(&dirty, &[3, 0, 0, 0]));
        let production = c.prove(&w);
        assert_eq!(strict, production, "default backend proof identity");
        assert!(!c.verify(&dirty, &[4, 0, 0, 0]));
        let mut corrupt = dirty.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 1;
        assert!(!c.verify(&corrupt, &[3, 0, 0, 0]));
        for attack in 1..=5 {
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prove(false, attack)));
            assert!(
                result.is_err() || !c.verify(&result.unwrap(), &[3, 0, 0, 0]),
                "copy/fixed/high-half/fringe/final-bit attack {attack} accepted"
            );
        }
        println!(
            "BN_PADDING_IDENTITY count=49 compact_Q=equal commitment=equal proof=equal bytes={} global_copy=reject fixed=reject high_half=reject fringe=reject final_bit=reject public=reject corrupt=reject",
            dirty.len()
        );
    }

    #[test]
    fn generic_padding_counts_and_packed_lanes() {
        use crate::trace::Operation;
        for count in [0usize, 1, 3, 4, 7, 8, 49, 63, 64, 65] {
            for pack in [1usize, 2, 4] {
                if count == 0 && pack != 1 {
                    continue;
                }
                let n = count * pack;
                let mut trace = Trace {
                    values: vec![None; 2 * n],
                    public: vec![],
                    ops: vec![],
                };
                for i in 0..n {
                    trace.ops.push(Operation {
                        kind: OpKind::Word(WordKind::Not),
                        inputs: vec![2 * i],
                        outputs: vec![2 * i + 1],
                    });
                }
                let mut w = (0..2 * n)
                    .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15))
                    .collect();
                trace.populate_wire_witness(&mut w);
                let mut t = Template::new(
                    OpKind::Word(WordKind::Not),
                    (0..n).collect(),
                    if pack == 1 {
                        128
                    } else {
                        count.next_power_of_two()
                    },
                );
                assert_eq!(t.pack, pack);
                if pack > 1 {
                    t.operations.pop();
                }
                compare_fill(&t, &trace, &w, 7);
                println!(
                    "padding count={count} pack={pack} modes=4 destinations=zero/ones/random old_words={} bounded_words={}",
                    3 * (t.table.r1cs.k() / 128) * (128 + count),
                    3 * (t.table.r1cs.k() / 128) * count.next_multiple_of(4)
                );
            }
        }
    }

    #[test]
    fn generic_padding_stores_are_bounded() {
        use crate::trace::Operation;
        let mut observed = Vec::new();
        for count in [0usize, 49] {
            let mut trace = Trace {
                values: vec![None; 2 * count],
                public: vec![],
                ops: vec![],
            };
            for i in 0..count {
                trace.ops.push(Operation {
                    kind: OpKind::Word(WordKind::Not),
                    inputs: vec![2 * i],
                    outputs: vec![2 * i + 1],
                });
            }
            let mut w = (0..2 * count).map(|i| i as u64).collect();
            trace.populate_wire_witness(&mut w);
            let t = Template::new(OpKind::Word(WordKind::Not), (0..count).collect(), 128);
            let k = t.table.r1cs.k();
            let mut z = vec![F128::new(u64::MAX, u64::MAX); k];
            let mut a = z.clone();
            let mut b = z.clone();
            t.fill(
                &trace,
                &w,
                7,
                SlotWitnessDest {
                    z: &mut z,
                    a: &mut a,
                    b: &mut b,
                    elide_padding_writes: true,
                    dead_padding_unread: true,
                },
            );
            let used_words = t.table.r1cs.useful_bits.div_ceil(128);
            let stores = t.stored_words.load(std::sync::atomic::Ordering::Relaxed);
            println!(
                "STORE count={count} width={k} used_words={used_words} capacity=128 words={stores} bytes={}",
                stores * 16
            );
            observed.push((stores, 3 * used_words * count.next_multiple_of(4)));
        }
        for (stores, bound) in observed {
            assert_eq!(
                stores, bound,
                "unread slot stores must be bounded by used columns times live prefix and rounded fringe"
            );
        }
    }

    #[test]
    fn generic_padding_floor_tracks_actual_producer() {
        use crate::{snarkpack::circuit::allocation_floor, trace::Operation};
        let mut observed = Vec::new();
        for count in [0usize, 49] {
            for pack in [1usize, 2, 4] {
                if count == 0 && pack != 1 {
                    continue;
                }
                let n = count * pack - usize::from(pack > 1);
                let mut trace = Trace {
                    values: vec![None; 2 * n],
                    public: vec![],
                    ops: vec![],
                };
                for i in 0..n {
                    trace.ops.push(Operation {
                        kind: OpKind::Word(WordKind::Not),
                        inputs: vec![2 * i],
                        outputs: vec![2 * i + 1],
                    });
                }
                let mut w = (0..2 * n).map(|i| i as u64).collect();
                trace.populate_wire_witness(&mut w);
                let t = Template::new(
                    OpKind::Word(WordKind::Not),
                    (0..n).collect(),
                    if pack == 1 {
                        128
                    } else {
                        count.next_power_of_two()
                    },
                );
                assert_eq!(t.pack, pack);
                let k = t.table.r1cs.k();
                let mut z = vec![F128::new(u64::MAX, u64::MAX); k];
                let mut a = z.clone();
                let mut b = z.clone();
                t.fill(
                    &trace,
                    &w,
                    7,
                    SlotWitnessDest {
                        z: &mut z,
                        a: &mut a,
                        b: &mut b,
                        elide_padding_writes: true,
                        dead_padding_unread: true,
                    },
                );
                let touched = t.stored_words.load(std::sync::atomic::Ordering::Relaxed) * 16;
                let registry = Registry::new(vec![TableType::from_block_r1cs(&t.table.r1cs)], 7);
                let union = UnionInstance::new(&registry, vec![count]);
                let g = Geometry {
                    tables: vec![TableGeometry {
                        kind: t.kind,
                        operations: n,
                        pack,
                        rows: n.div_ceil(pack),
                        useful_bits: t.table.r1cs.useful_bits,
                        width: k,
                        ports: t.io().len(),
                    }],
                    width_sum: k,
                    capacity: 128,
                    padded_bits: union.packed_len() * 128,
                    dense_words: union.dense_words(),
                    committed_words: union.committed_words(),
                    copy_cells: 0,
                    copy_classes: 0,
                    wired_cells: 0,
                };
                let floor = allocation_floor(&g).unwrap() as usize;
                let q = g.committed_words * 16;
                let combine = |generic: usize| {
                    if g.committed_words == union.packed_len() {
                        generic.max(q)
                    } else {
                        generic + q
                    }
                };
                let used_words = t.table.r1cs.useful_bits.div_ceil(128);
                println!(
                    "FLOOR count={count} pack={pack} rows={} width={k} used_words={used_words} floor={floor} producer_bytes={touched} q_bytes={q}",
                    g.tables[0].rows
                );
                observed.push((floor, combine(k * count * 3 / 8), combine(touched)));
                assert_eq!(touched, used_words * 128 * count.next_multiple_of(4) * 3 / 8);
            }
        }
        for (floor, expected, observed_upper) in observed {
            assert_eq!(floor, expected);
            assert!(
                observed_upper <= floor + 3 * (512 * 4 * 4 / 8),
                "producer stores must stay within dead-column-reduced bound"
            );
        }
    }

    fn compare_fill(t: &Template, trace: &Trace, w: &WitnessFiller, nu: usize) {
        if matches!(t.source, Source::Hash) {
            compare_fill_mode(t, trace, w, nu, false, false, 1);
            return;
        }
        for (elide, unread, poison) in [
            (false, false, 1),
            (false, true, 2),
            (true, false, 0),
            (true, true, 0),
            (true, true, 1),
            (true, true, 2),
        ] {
            compare_fill_mode(t, trace, w, nu, elide, unread, poison);
        }
    }

    fn compare_fill_mode(
        t: &Template,
        trace: &Trace,
        w: &WitnessFiller,
        nu: usize,
        elide: bool,
        unread: bool,
        poison: usize,
    ) -> Vec<u8> {
        let k = t.table.r1cs.k();
        let initial = (0..(k / 128) << nu)
            .map(|i| match poison {
                0 => F128::ZERO,
                1 => F128::new(u64::MAX, u64::MAX),
                _ => F128::new(
                    (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15),
                    (i as u64 + 7).wrapping_mul(0xd1b54a32d192ed03),
                ),
            })
            .collect::<Vec<_>>();
        let mut z = initial.clone();
        let mut a = z.clone();
        let mut b = z.clone();
        t.scalar_rows.store(0, std::sync::atomic::Ordering::Relaxed);
        t.stored_words
            .store(0, std::sync::atomic::Ordering::Relaxed);
        t.task_rows.lock().unwrap().clear();
        let stripe = t.fill(
            trace,
            w,
            nu,
            SlotWitnessDest {
                z: &mut z,
                a: &mut a,
                b: &mut b,
                elide_padding_writes: elide,
                dead_padding_unread: unread,
            },
        );
        let scalar_rows = t.scalar_rows.load(std::sync::atomic::Ordering::Relaxed);
        let count = t.operations.len().div_ceil(t.pack);
        let elide_active = elide && nu >= 6;
        let used_words = if elide_active {
            t.table.r1cs.useful_bits.div_ceil(128)
        } else {
            k / 128
        };
        let end = if elide_active {
            count.next_multiple_of(4)
        } else {
            1 << nu
        };
        if !matches!(t.source, Source::Hash) {
            assert_eq!(
                t.stored_words.load(std::sync::atomic::Ordering::Relaxed),
                3 * used_words * end,
                "exact production Z/A/B stores"
            );
        }
        for row in 0..1 << nu {
            let reference = if row < t.operations.len().div_ceil(t.pack) {
                t.row(trace, w, row)
            } else {
                vec![false; k]
            };
            let ar = t.table.r1cs.apply_a(&reference);
            let br = t.table.r1cs.apply_b(&reference);
            assert_eq!(t.table.r1cs.apply_c(&reference), reference);
            for (actual, expected) in [(&z, &reference), (&a, &ar), (&b, &br)] {
                for (i, &bit) in expected.iter().enumerate() {
                    let address = (i / 128 << nu) + row;
                    let word = actual[address];
                    if row >= end || i / 128 >= used_words {
                        assert_eq!(word, initial[address], "unread tail or dead column must stay untouched");
                        continue;
                    }
                    let value = if i % 128 < 64 {
                        word.lo >> (i % 64)
                    } else {
                        word.hi >> (i % 64)
                    };
                    assert_eq!(value & 1, bit as u64, "row={row} bit={i}");
                }
            }
            // The count-aware consumer reads ceil(count / 8) full bytes per
            // plane up to useful_bits. When dead_padding_unread is certified
            // under active elision, dead columns stay untouched; otherwise all
            // k plane bytes are written.
            if row < count.next_multiple_of(8) {
                let stripe_bits = if elide_active && unread {
                    used_words * 128
                } else {
                    k
                };
                for (i, &bit) in reference.iter().enumerate().take(stripe_bits) {
                    assert_eq!((stripe[row / 8 * k + i] >> (row % 8)) & 1, bit as u8);
                }
            }
        }
        assert_eq!(
            scalar_rows, 0,
            "production fill must avoid scalar Boolean rows"
        );
        stripe
    }

    #[test]
    fn generic_stripe_pool_reuses_and_rewrites_consumed_bytes() {
        use crate::trace::Operation;
        use flock_core::scratch::give_u8;
        const CHILD: &str = "FLOCK_BN254_STRIPE_POOL_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // The existing unit executable gets its own global scratch pool.
            // No parallel parent test can take the seed or return a competitor.
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "backend::tests::generic_stripe_pool_reuses_and_rewrites_consumed_bytes",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            println!("{stdout}");
            assert!(output.status.success(), "isolated pool check failed:\n{stdout}\n{stderr}");
            assert!(stdout.contains("POOL_ORACLE cases="), "child must execute the oracle");
            return;
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let mut cases = 0;
        let mut check = |t: &Template, trace: &Trace, w: &WitnessFiller, nu: usize, elide: bool, unread: bool, poison: usize| {
            let len = t.table.r1cs.k() * (1usize << nu) / 8;
            let seed = (0..len)
                .map(|i| match poison {
                    0 => 0,
                    1 => u8::MAX,
                    _ => (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15).rotate_left(19) as u8,
                })
                .collect::<Vec<_>>();
            let pointer = seed.as_ptr();
            give_u8(seed);
            // With only this test in the child, the seed remains allocated in
            // the pool until real fill takes it. A fresh vec cannot alias it.
            let stripe = pool.install(|| compare_fill_mode(t, trace, w, nu, elide, unread, poison));
            assert_eq!(stripe.as_ptr(), pointer, "real Template::fill must reuse seeded U8 allocation");
            let k = t.table.r1cs.k();
            let count = t.operations.len().div_ceil(t.pack);
            let weights = (0..1usize << nu)
                .map(|i| F128::new(i as u64 + 1, (i as u64 + 3).wrapping_mul(0xd1b54a32d192ed03)))
                .collect::<Vec<_>>();
            let folded = flock_core::lincheck::partial_fold_packed_z_rows_padded(
                &stripe, nu + t.table.r1cs.k_log, t.table.r1cs.k_log,
                t.table.r1cs.useful_bits, &weights, count,
            );
            let mut expected = vec![F128::ZERO; k];
            for (row, &weight) in weights[..count].iter().enumerate() {
                for (i, bit) in t.row(trace, w, row).into_iter().enumerate().take(t.table.r1cs.useful_bits) {
                    if bit { expected[i] += weight; }
                }
            }
            assert_eq!(folded, expected, "shipping count-aware stripe fold must match scalar rows");
            cases += 1;
            stripe
        };
        for (count, pack, nu) in [
            (49usize, 1usize, 7), (0, 1, 7), (1, 1, 4), (3, 2, 4),
            (7, 1, 4), (8, 1, 4), (9, 2, 4), (49, 2, 7),
            (49, 4, 7), (63, 1, 7), (64, 1, 7), (65, 1, 8), (128, 1, 7),
        ] {
            let n = count * pack;
            let mut trace = Trace { values: vec![None; 2 * n], public: vec![], ops: vec![] };
            for i in 0..n {
                trace.ops.push(Operation {
                    kind: OpKind::Word(WordKind::Not),
                    inputs: vec![2 * i], outputs: vec![2 * i + 1],
                });
            }
            let mut w = (0..2 * n).map(|i| (i as u64).wrapping_mul(0xd1b54a32d192ed03)).collect();
            trace.populate_wire_witness(&mut w);
            let mut t = Template::new(
                OpKind::Word(WordKind::Not), (0..n).collect(),
                if pack == 1 { 1 << nu } else { count.next_power_of_two() },
            );
            assert_eq!(t.pack, pack);
            if pack > 1 { t.operations.pop(); }
            for poison in 0..3 {
                for (elide, unread) in [(false, false), (false, true), (true, false), (true, true)] {
                    drop(check(&t, &trace, &w, nu, elide, unread, poison));
                }
            }
        }
        // Decode the real stripe into the existing scalar/global-copy oracle,
        // including public input, fixed constants and a linked arithmetic row.
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, BASE_MODULUS);
        let input = BigUint::new_inout(&builder, 4);
        let factor = BigUint { limbs: vec![builder.add_constant_64(7), builder.add_constant_64(0),
            builder.add_constant_64(0), builder.add_constant_64(0)] };
        let product = field.mul(&builder, &input, &factor);
        field.mul(&builder, &product, &factor);
        let c = CompiledTrace::new(builder.build());
        let w = c.populate_witness(|w| input.populate_limbs(w, &[3, 0, 0, 0]));
        let w = c.expanded_witness(&w);
        for poison in 0..3 {
            let rows = c.templates.iter().map(|t| {
                let stripe = check(t, &c.trace, &w, c.registry.nu(), true, true, poison);
                let k = t.table.r1cs.k();
                (0..t.operations.len().div_ceil(t.pack)).map(|row| {
                    (0..k).map(|i| (stripe[row / 8 * k + i] >> (row % 8)) & 1 != 0).collect()
                }).collect()
            }).collect::<Vec<_>>();
            assert!(wiring_ok(&c, &rows, &[3, 0, 0, 0]));
            assert!(!wiring_ok(&c, &rows, &[4, 0, 0, 0]));
        }
        println!("POOL_ORACLE cases={cases} poison=zero/ones/random scalar=equal global_copy=equal public=reject");
    }

    #[test]
    fn packed_arithmetic_boundaries_partial_lanes_and_invalid_outputs() {
        for modulus in [FieldModulus::Base, FieldModulus::Scalar] {
            for kind in [Kind::Mul, Kind::Add, Kind::Sub] {
                let builder = CircuitBuilder::new();
                let field = PrimeField::new(&builder, modulus.limbs());
                let mut inputs = Vec::new();
                for _ in 0..17 {
                    let a = BigUint::new_witness(&builder, 4);
                    let b = BigUint::new_witness(&builder, 4);
                    match kind {
                        Kind::Mul => field.mul(&builder, &a, &b),
                        Kind::Add => field.add(&builder, &a, &b),
                        Kind::Sub => field.sub(&builder, &a, &b),
                    };
                    inputs.push((a, b));
                }
                let trace = builder.build();
                let mut w = trace.new_witness_filler();
                let mut seed = 0x91e1_0da5_c79e_7b1du64;
                for (i, (a, b)) in inputs.iter().enumerate() {
                    let mut next = || {
                        let mut words = [0; 4];
                        for word in &mut words {
                            seed ^= seed << 13;
                            seed ^= seed >> 7;
                            seed ^= seed << 17;
                            *word = seed;
                        }
                        words[3] >>= 3;
                        words
                    };
                    let mut x = next();
                    let mut y = next();
                    if i == 0 {
                        x = [0; 4];
                        y = [0; 4];
                    }
                    if i == 1 {
                        x = modulus.limbs();
                        x[0] -= 1;
                        y = x;
                    }
                    a.populate_limbs(&mut w, &x);
                    b.populate_limbs(&mut w, &y);
                }
                trace.populate_wire_witness(&mut w);
                let t = Template::new(OpKind::Field(modulus, kind), (0..17).collect(), 16);
                compare_fill(&t, &trace, &w, 4);
                w[trace.ops[0].outputs[0]] ^= 1;
                compare_fill(&t, &trace, &w, 4);
                assert!(!t.table.satisfies(&t.row(&trace, &w, 0)));
                // Congruent, noncanonical supplied result must stay supplied and fail.
                for (&wire, word) in trace.ops[0].outputs.iter().zip(modulus.limbs()) {
                    w[wire] = word;
                }
                compare_fill(&t, &trace, &w, 4);
                assert!(!t.table.satisfies(&t.row(&trace, &w, 0)));
                let mut above = modulus.limbs();
                above[0] += 1;
                for raw in [modulus.limbs(), above, [u64::MAX; 4]] {
                    inputs[0].0.populate_limbs(&mut w, &raw);
                    trace.populate_wire_witness(&mut w);
                    compare_fill(&t, &trace, &w, 4);
                    assert!(!t.table.satisfies(&t.row(&trace, &w, 0)));
                }
            }
        }
    }

    #[test]
    fn packed_word_tables_and_inverse_match_scalar() {
        use crate::trace::Operation;
        for kind in [
            WordKind::Not,
            WordKind::And,
            WordKind::Or,
            WordKind::Xor,
            WordKind::Select,
            WordKind::Eq,
            WordKind::Shl,
            WordKind::AssertEq,
            WordKind::AssertEqCond,
            WordKind::RangeQ,
            WordKind::RangeR,
        ] {
            let table = WordTable::new(kind);
            let width = table.inputs + table.outputs;
            let mut trace = Trace {
                values: vec![None; 17 * width],
                public: vec![],
                ops: vec![],
            };
            for row in 0..17 {
                trace.ops.push(Operation {
                    kind: OpKind::Word(kind),
                    inputs: (row * width..row * width + table.inputs).collect(),
                    outputs: (row * width + table.inputs..(row + 1) * width).collect(),
                });
            }
            let mut w = (0..trace.values.len())
                .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .collect::<Vec<_>>();
            if kind == WordKind::Shl {
                for op in &trace.ops {
                    w[op.inputs[1]] &= 63;
                }
            }
            trace.populate_wire_witness(&mut w);
            let t = Template::new(OpKind::Word(kind), (0..17).collect(), 16);
            compare_fill(&t, &trace, &w, 4);
            if table.outputs > 0 {
                w[trace.ops[0].outputs[0]] ^= 1;
            }
            compare_fill(&t, &trace, &w, 4);
        }
        let builder = CircuitBuilder::new();
        let field = PrimeField::new(&builder, BASE_MODULUS);
        let a = BigUint::new_witness(&builder, 4);
        let inverse = field.inverse(&builder, &a);
        let trace = builder.build();
        let mut w = trace.new_witness_filler();
        a.populate_limbs(&mut w, &[3, 0, 0, 0]);
        trace.populate_wire_witness(&mut w);
        let t = Template::new(OpKind::Field(FieldModulus::Base, Kind::Mul), vec![0], 16);
        compare_fill(&t, &trace, &w, 4);
        w[inverse.limbs[0]] ^= 1;
        compare_fill(&t, &trace, &w, 4);
    }
    fn wiring_ok(c: &CompiledTrace, rows: &[Vec<Vec<bool>>], public: &[u64]) -> bool {
        let mut values = HashMap::new();
        let mut slot = 0;
        let nu = c.registry.nu();
        for (t, rows) in c.templates.iter().zip(rows) {
            let io = t.io();
            for (row, z) in rows.iter().enumerate() {
                if !t.table.satisfies(z) {
                    return false;
                }
                for (p, port) in io.iter().enumerate() {
                    let bits = &z[port.word_col * 128..port.word_col * 128 + 128];
                    let mut lo = 0;
                    let mut hi = 0;
                    for (i, &bit) in bits.iter().enumerate() {
                        if i < 64 {
                            lo |= (bit as u64) << i;
                        } else {
                            hi |= (bit as u64) << (i - 64);
                        }
                    }
                    values.insert(((slot + p) << nu) + row, F128::new(lo, hi));
                }
            }
            slot += io.len();
        }
        for (i, v) in c.public(public).into_iter().enumerate() {
            values.insert((slot << nu) + i, v);
        }
        c.circuit
            .wires()
            .iter()
            .all(|class| class.iter().all(|i| values.get(i) == values.get(&class[0])))
    }
    #[test]
    fn weighted_scalar_packed_and_global_binding() {
        let b = CircuitBuilder::new();
        let rho = BigUint::new_witness(&b, 4);
        let x = BigUint::new_inout(&b, 4);
        let zero = BigUint {
            limbs: vec![b.add_constant_64(0); 4],
        };
        let first = b.weighted_mac(&rho, &x, &zero);
        let second = b.weighted_mac(&rho, &x, &first);
        let trace = b.build();
        let mut w = trace.new_witness_filler();
        rho.populate_limbs(&mut w, &[0, 0, 1, 0]);
        let mut xvalue = crate::SCALAR_MODULUS;
        xvalue[0] -= 1;
        x.populate_limbs(&mut w, &xvalue);
        trace.populate_wire_witness(&mut w);
        let t = Template::new(OpKind::WeightedMac, vec![0, 1], 16);
        compare_fill(&t, &trace, &w, 4);
        w[second.limbs[0]] ^= 1;
        compare_fill(&t, &trace, &w, 4);
        assert!(!t.table.satisfies(&t.row(&trace, &w, 1)));
        let c = CompiledTrace::new(trace);
        let mut w = c.populate_witness(|w| {
            rho.populate_limbs(w, &[7, 0, 0, 0]);
            x.populate_limbs(w, &[9, 0, 0, 0]);
        });
        w = c.expanded_witness(&w);
        let mut rows = vec![vec![
            c.templates[0].row(&c.trace, &w, 0),
            c.templates[0].row(&c.trace, &w, 1),
        ]];
        assert!(wiring_ok(&c, &rows, &[9, 0, 0, 0]));
        w[rho.limbs[0]] = 11;
        c.trace.populate_wire_witness(&mut w);
        rows[0][1] = c.templates[0].row(&c.trace, &w, 1);
        assert!(c.templates[0].table.satisfies(&rows[0][1]));
        assert!(!wiring_ok(&c, &rows, &[9, 0, 0, 0]));
    }

    #[test]
    fn weighted_hash_bridge_packed_and_copy_binding() {
        let b = CircuitBuilder::new();
        let input = BigUint::new_inout(&b, 2);
        let output = transcript::xof(&b, &input.limbs, 2);
        let rho = transcript::coefficient(&b, output[0], output[1]);
        let trace = b.build();
        let c = CompiledTrace::new(trace);
        let w = c.populate_witness(|w| input.populate_limbs(w, &[19, 23]));
        let w = c.expanded_witness(&w);
        let rows_for = |w: &WitnessFiller| {
            c.templates
                .iter()
                .map(|t| {
                    (0..t.operations.len().div_ceil(t.pack))
                        .map(|row| t.row(&c.trace, w, row))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let rows = rows_for(&w);
        assert!(wiring_ok(&c, &rows, &[19, 23]));
        for t in &c.templates {
            compare_fill(t, &c.trace, &w, c.registry.nu());
        }
        // All rows locally valid after a public-input alteration and full advice regeneration.
        let mut changed = w.clone();
        changed[input.limbs[0]] ^= 1;
        c.trace.populate_wire_witness(&mut changed);
        let changed_rows = rows_for(&changed);
        for (t, rows) in c.templates.iter().zip(&changed_rows) {
            assert!(rows.iter().all(|z| t.table.satisfies(z)));
        }
        assert!(!wiring_ok(&c, &changed_rows, &[19, 23]));
        assert!(wiring_ok(&c, &changed_rows, &[18, 23]));
        // Alternate bridges and Fr arithmetic are individually valid; original hash is retained.
        let mut mixed = changed_rows;
        let hash_index = c
            .templates
            .iter()
            .position(|t| matches!(t.source, Source::Hash))
            .unwrap();
        mixed[hash_index] = rows[hash_index].clone();
        assert!(!wiring_ok(&c, &mixed, &[18, 23]));
        // A different IV plus every recomputed descendant still fails fixed binding.
        let mut seed = w.clone();
        let hash_op = c
            .trace
            .ops
            .iter()
            .find(|o| o.kind == OpKind::Blake3)
            .unwrap();
        seed[hash_op.inputs[0]] ^= 1;
        c.trace.populate_wire_witness(&mut seed);
        let seed_rows = rows_for(&seed);
        for (t, rows) in c.templates.iter().zip(&seed_rows) {
            assert!(rows.iter().all(|z| t.table.satisfies(z)));
        }
        assert!(!wiring_ok(&c, &seed_rows, &[19, 23]));
        // Checker must preserve supplied tampered hash output, not replace it with native output.
        let mut supplied = w.clone();
        supplied[output[0]] ^= 1;
        let t = &c.templates[hash_index];
        assert!(!t.table.satisfies(&t.row(&c.trace, &supplied, 0)));
        let arithmetic = c
            .trace
            .ops
            .iter()
            .position(|o| o.outputs == rho.limbs)
            .unwrap();
        let mut forged = w.clone();
        forged[output[0]] ^= 1;
        let op = &c.trace.ops[arithmetic];
        let a = integer(
            &op.inputs[..4]
                .iter()
                .map(|&i| forged[i])
                .collect::<Vec<_>>(),
        );
        let value = a + 1u32;
        let mut digits = value.to_u64_digits();
        digits.resize(4, 0);
        rho.populate_limbs(&mut forged, &digits);
        let mut forged_rows = rows_for(&forged);
        forged_rows[hash_index] = rows[hash_index].clone();
        for (t, rows) in c.templates.iter().zip(&forged_rows) {
            assert!(rows.iter().all(|z| t.table.satisfies(z)));
        }
        assert!(!wiring_ok(&c, &forged_rows, &[19, 23]));
    }

    #[test]
    fn coordinated_rows_cannot_break_copy_or_zero_high_halves() {
        let b = CircuitBuilder::new();
        let f = PrimeField::new(&b, BASE_MODULUS);
        let a = BigUint::new_inout(&b, 4);
        let d = BigUint::new_witness(&b, 4);
        let first = f.mul(&b, &a, &d);
        f.mul(&b, &first, &d);
        let trace = b.build();
        let mut w = trace.new_witness_filler();
        a.populate_limbs(&mut w, &[3, 0, 0, 0]);
        d.populate_limbs(&mut w, &[3, 0, 0, 0]);
        trace.populate_wire_witness(&mut w);
        let c = CompiledTrace::new(trace);
        let regenerated = c.populate_witness(|w| {
            a.populate_limbs(w, &[3, 0, 0, 0]);
            d.populate_limbs(w, &[3, 0, 0, 0]);
        });
        assert_eq!(regenerated, w);
        let w = c.expanded_witness(&w);
        let mut rows = c
            .templates
            .iter()
            .map(|t| {
                (0..t.operations.len().div_ceil(t.pack))
                    .map(|r| t.row(&c.trace, &w, r))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &[3, 0, 0, 0]));
        let t = &c.templates[0];
        let original = rows[0][0].clone();
        rows[0][0][64] = true;
        assert!(!t.table.satisfies(&rows[0][0]));
        rows[0][0] = original.clone();
        rows[0][0][t.table.one] = false;
        assert!(!t.table.satisfies(&rows[0][0]));
        let mut changed = w.clone();
        changed[d.limbs[0]] = 4;
        changed[first.limbs[0]] = 12;
        rows[0][0] = t.row(&c.trace, &changed, 0);
        assert!(t.table.satisfies(&rows[0][0]));
        assert!(!wiring_ok(&c, &rows, &[3, 0, 0, 0]));
        rows[0][0] = original;
        assert!(!wiring_ok(&c, &rows, &[4, 0, 0, 0]));
    }
    #[test]
    fn fused_fp2_packed_matrix_oracle() {
        use crate::extension::{Context,Element,Fp2};
        use ark_bn254::{Fq,Fq2};
        for (count,capacity) in [(1usize,16usize),(63,128),(64,128),(65,128),(65,16)] {
            let builder=CircuitBuilder::new(); let ctx=Context::new(&builder);
            let inputs=(0..count).map(|_| {
                let x=Fp2::input(&ctx); let y=Fp2::input(&ctx); let out=x.mul(&ctx,&y);
                (x,y,out)
            }).collect::<Vec<_>>();
            let trace=builder.build(); let mut w=trace.new_witness_filler();
            for (i,(x,y,_)) in inputs.iter().enumerate() {
                x.populate(&mut w,Fq2::new(-Fq::from(i as u64+1),Fq::from(17u64)));
                y.populate(&mut w,Fq2::new(Fq::from(29u64),-Fq::from(i as u64+2)));
            }
            trace.populate_wire_witness(&mut w);
            let ids=trace.ops.iter().enumerate().filter_map(|(i,o)|(o.kind==OpKind::Fp2Mul).then_some(i)).collect();
            let t=Template::new(OpKind::Fp2Mul,ids,capacity);
            for row in 0..count.div_ceil(t.pack) { assert!(t.table.satisfies(&t.row(&trace,&w,row))); }
            let nu=capacity.ilog2() as usize;
            compare_fill_mode(&t,&trace,&w,nu,false,false,1);
            compare_fill_mode(&t,&trace,&w,nu,true,true,2);
            for wire in [inputs[count-1].2.wires()[0],inputs[count-1].2.wires()[7]] {
                let mut bad=w.clone(); bad[wire]^=1;
                compare_fill_mode(&t,&trace,&bad,nu,false,false,2);
                assert!(!t.table.satisfies(&t.row(&trace,&bad,(count-1)/t.pack)));
            }
            println!("FUSED_PACKED count={count} pack={} capacity={capacity} scalar_ZAB=true supplied_bad_output_ZAB=true poisoned_destinations=true",t.pack);
        }
    }

    /// Fp2Mul-only trace with random canonical inputs and evaluated outputs.
    fn fp2_trace(count: usize, mut seed: u64) -> (Trace, WitnessFiller) {
        use crate::trace::{Operation, limbs};
        let p = integer(&BASE_MODULUS);
        let mut trace = Trace { values: vec![None; 24 * count], public: vec![], ops: vec![] };
        let mut w = vec![0u64; 24 * count];
        for i in 0..count {
            trace.ops.push(Operation {
                kind: OpKind::Fp2Mul,
                inputs: (24 * i..24 * i + 16).collect(),
                outputs: (24 * i + 16..24 * i + 24).collect(),
            });
            for c in 0..4 {
                let words: [u64; 4] = std::array::from_fn(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                });
                w[24 * i + 4 * c..24 * i + 4 * c + 4].copy_from_slice(&limbs(integer(&words) % &p));
            }
        }
        trace.populate_wire_witness(&mut w);
        (trace, w)
    }

    /// BLAKE3 of the Z/A/B buffers and consumed stripe groups: returns
    /// `(full_digest, live_digest)` where `live_digest` covers the used
    /// columns and live/fringe rows only.
    fn fill_digest(t: &Template, trace: &Trace, w: &WitnessFiller, nu: usize, elide: bool, poison: usize) -> (String, String) {
        let k = t.table.r1cs.k();
        let cap = 1usize << nu;
        let initial = (0..(k / 128) << nu)
            .map(|i| match poison {
                0 => F128::ZERO,
                1 => F128::new(u64::MAX, u64::MAX),
                _ => F128::new(
                    (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15),
                    (i as u64 + 7).wrapping_mul(0xd1b54a32d192ed03),
                ),
            })
            .collect::<Vec<_>>();
        let mut z = initial.clone();
        let mut a = initial.clone();
        let mut b = initial.clone();
        let stripe = t.fill(
            trace,
            w,
            nu,
            SlotWitnessDest {
                z: &mut z,
                a: &mut a,
                b: &mut b,
                elide_padding_writes: elide,
                dead_padding_unread: true,
            },
        );
        let rows = t.operations.len().div_ceil(t.pack);
        let used_words = t.table.r1cs.useful_bits.div_ceil(128);
        let live_end = rows.next_multiple_of(4);
        if elide && nu >= 6 {
            for buffer in [&z, &a, &b] {
                for col in 0..k / 128 {
                    let base = col << nu;
                    let start = if col < used_words { live_end } else { 0 };
                    assert_eq!(
                        &buffer[base + start..base + cap],
                        &initial[base + start..base + cap],
                        "unread rows and dead columns must stay untouched under elision"
                    );
                }
            }
        }
        let mut full = blake3::Hasher::new();
        for buffer in [&z, &a, &b] {
            for chunk in buffer.chunks(4096) {
                let bytes = chunk
                    .iter()
                    .flat_map(|v| v.lo.to_le_bytes().into_iter().chain(v.hi.to_le_bytes()))
                    .collect::<Vec<_>>();
                full.update(&bytes);
            }
        }
        full.update(&stripe[..rows.div_ceil(8) * k]);
        let mut live = blake3::Hasher::new();
        for buffer in [&z, &a, &b] {
            for col in 0..used_words {
                let base = col << nu;
                let bytes = buffer[base..base + live_end]
                    .iter()
                    .flat_map(|v| v.lo.to_le_bytes().into_iter().chain(v.hi.to_le_bytes()))
                    .collect::<Vec<_>>();
                live.update(&bytes);
            }
        }
        for group in 0..rows.div_ceil(8) {
            live.update(&stripe[group * k..group * k + used_words * 128]);
        }
        (full.finalize().to_hex().to_string(), live.finalize().to_hex().to_string())
    }

    #[test]
    fn fp2_gate_evaluation_reuses_recent_expressions() {
        let t = Template::new(OpKind::Fp2Mul, vec![0], 16);
        let terms = t.table.gates.iter().map(|g| match g {
            Gate::Input => 0,
            Gate::Linear(x) | Gate::Zero(x) => x.len(),
            Gate::Product(x, y) => x.len() + y.len(),
        }).sum::<usize>();
        let reads = t.plane_reads();
        println!("FP2_PLANE_READS per_block={reads} expression_terms={terms}");
        assert!(2 * reads < terms, "operands must start from recent expressions instead of rereading every term");
    }

    #[test]
    fn fp2_gate_evaluation_amortizes_reads_over_rows() {
        let t = Template::new(OpKind::Fp2Mul, vec![0], 16);
        let per_row = t.plane_reads() / ROWS;
        println!("FP2_PLANE_READS_PER_ROW {per_row} rows_per_pass={ROWS}");
        assert!(per_row < 16_000, "each program read must serve more rows");
    }

    #[test]
    fn tile_transposes_exchange_axes() {
        let mut seed = 0x853c_49e6_748f_ea9bu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut bits = [[0u64; LANES]; 64];
        bits.iter_mut().flatten().for_each(|v| *v = next());
        let original = bits;
        transpose(&mut bits);
        for (i, j, t) in (0..64).flat_map(|i| (0..64).flat_map(move |j| (0..LANES).map(move |t| (i, j, t)))) {
            assert_eq!((bits[i][t] >> j) & 1, (original[j][t] >> i) & 1, "bit tile {t} ({i},{j})");
        }
        let mut bytes = [[0u64; LANES]; 8];
        bytes.iter_mut().flatten().for_each(|v| *v = next());
        let original = bytes;
        transpose_bytes(&mut bytes);
        for (i, j, t) in (0..8).flat_map(|i| (0..8).flat_map(move |j| (0..LANES).map(move |t| (i, j, t)))) {
            assert_eq!((bytes[i][t] >> (8 * j)) & 0xff, (original[j][t] >> (8 * i)) & 0xff, "byte tile {t} ({i},{j})");
        }
    }

    #[test]
    fn fp2_packed_fill_matches_incumbent_bytes() {
        use crate::trace::limbs;
        // Pinned packed Z/A/B and stripe digests of these cases; packed-versus-scalar
        // row equality is checked separately through `compare_fill_mode`.
        const INCUMBENT: &[&str] = &[
            "d61ef641a582590dd3fa10ba7ff9bf128cac313ec09204120d4d5e13d21c8b23",
            "d61ef641a582590dd3fa10ba7ff9bf128cac313ec09204120d4d5e13d21c8b23",
            "b412512b132cc78a284e15709812a4be22557412c34427629c39b88d93c0989c",
            "b412512b132cc78a284e15709812a4be22557412c34427629c39b88d93c0989c",
            "db52645531634bc31be1689153b7d0fe0d557ae94b44c75ec33dbff0b58b934a",
            "db52645531634bc31be1689153b7d0fe0d557ae94b44c75ec33dbff0b58b934a",
            "68937adf3fd4a0f6f1485fd87206c476f88b27b5fb719f8196dd2637fe2149b9",
            "68937adf3fd4a0f6f1485fd87206c476f88b27b5fb719f8196dd2637fe2149b9",
            "3fd017e9447173ab55ea8960c2eb189dd043362afed9d981d1ffe47257d9c6f0",
            "3fd017e9447173ab55ea8960c2eb189dd043362afed9d981d1ffe47257d9c6f0",
            "e0702c0f9054420ed01d30f33f90b2908a0b160b2a153ea05faf47f5df546a90",
            "e0702c0f9054420ed01d30f33f90b2908a0b160b2a153ea05faf47f5df546a90",
            "dfbca5aee4fd14bf671ee808cb08f1281728346d0b9920e5832fbc7eeec518b6",
            "6dbc770ff2671ada0db46fe84cdba5b0787ef15b7e39d0a2d3a5639b44bf5d7d",
            "a2a9bfeb3a255db9f588cd7d4928ead4eb1aac397ebe203cb468f4afcd91fb4d",
            "4150f891dbaafa3bdefabacfdd538dd48a92da6c20db351b457c94b68ca832bf",
            "05a277b599a7cf044621512477a28139949966e59b4a7bf9b46dd44da0d459f4",
            "05a277b599a7cf044621512477a28139949966e59b4a7bf9b46dd44da0d459f4",
            "bbd833d805f0a996b533ca2182417ebed14b80453da052d02e95d543f1ba620c",
            "bbd833d805f0a996b533ca2182417ebed14b80453da052d02e95d543f1ba620c",
            "14116aee816d922113cae8bbc45faa9b49c3a7e5208fe545e53d527305dea796",
            "91fa587f54798d8b8b91abe8089537f6088af44cd8c448a7ffac85701ed2ead8",
            "b7264ac311992fa62fef2b2939270b63576d53ba51beafd3fc3ae411805dea85",
            "77df64530baa4f4b69e0ce450f135449fb3729c20fff2d6fb162d0ad786b2f75",
            "b9ed2ba485cf9200ca923a2467f3e3a9fa59e3e46076227a015867e81a334972",
            "b9ed2ba485cf9200ca923a2467f3e3a9fa59e3e46076227a015867e81a334972",
            "b4500435e415fc68a10d50d76d37283b997423f462550771aaa36f98bda90d1c",
            "b4500435e415fc68a10d50d76d37283b997423f462550771aaa36f98bda90d1c",
            "03f1d76db96be80441c1a86e1091fcf96968883ee32bbae7d5dbb039112f7493",
            "03f1d76db96be80441c1a86e1091fcf96968883ee32bbae7d5dbb039112f7493",
            "a90d7be56d052e303bd93b374b323d8587854ce042b50b4a475773a71f07f4a3",
            "a90d7be56d052e303bd93b374b323d8587854ce042b50b4a475773a71f07f4a3",
            "c366a3c931975475e698485cb5f7aa436db31916e820b6928e78a47a351ce286",
            "d20803975c11c1f75e21393373ae6195db6d0f4c18f296a65a2bdf31a8c954b2",
            "1a61a09977e3037d401c3e9e8dae3e6da1aae56bf08b70b6e1ead3c6a47f2896",
            "829960246d965599c4b22702d0309bcc3ea7784305384e40c14c9d666ecc4d2d",
        ];
        let p = integer(&BASE_MODULUS);
        let mut digests = Vec::new();
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for (count, capacity) in [
            (1usize, 16usize),
            (63, 64),
            (64, 64),
            (65, 128),
            (65, 16),
            (1500, 2048),
            (255, 256),
            (256, 256),
            (257, 512),
        ] {
            let (trace, honest) = fp2_trace(count, 0x2545_f491_4f6c_dd1d ^ count as u64);
            let mut boundary = honest.clone();
            let max = limbs(&p - 1u32);
            for c in 0..4 {
                boundary[4 * c..4 * c + 4].copy_from_slice(&max);
            }
            trace.populate_wire_witness(&mut boundary);
            // Supplied outputs stay as given: a wrong canonical value, a congruent
            // noncanonical value and a noncanonical input with stale outputs.
            let mut malformed = boundary.clone();
            let op = &trace.ops[0];
            malformed[op.outputs[0]] ^= 1;
            let op = &trace.ops[count / 2];
            let r = integer(&op.outputs[..4].iter().map(|&i| malformed[i]).collect::<Vec<_>>());
            for (&wire, limb) in op.outputs[..4].iter().zip(limbs(r + &p)) {
                malformed[wire] = limb;
            }
            let op = &trace.ops[count - 1];
            for (&wire, limb) in op.inputs[4..8].iter().zip(limbs(&p + 1u32)) {
                malformed[wire] = limb;
            }
            malformed[op.outputs[7]] ^= 1 << 63;
            let t = Template::new(OpKind::Fp2Mul, (0..count).collect(), capacity);
            let nu = capacity.ilog2() as usize;
            for (name, w) in [("honest", &honest), ("malformed", &malformed)] {
                let mut ref_live = None;
                for (elide, poison) in [(false, 1), (true, 2)] {
                    let (full, live) = fill_digest(&t, &trace, w, nu, elide, poison);
                    // One task covers every row: whole passes up to the final fringe.
                    let (whole_full, whole_live) = single.install(|| fill_digest(&t, &trace, w, nu, elide, poison));
                    assert_eq!(whole_live, live, "live fill bytes must not depend on the task partition");
                    if let Some(prev) = &ref_live {
                        assert_eq!(&live, prev, "elided live columns and stripe must match full fill");
                    } else {
                        ref_live = Some(live);
                    }
                    let idx = digests.len();
                    if !elide || nu < 6 {
                        assert_eq!(whole_full, full, "full fill bytes must not depend on the task partition");
                        assert_eq!(full, INCUMBENT[idx], "packed Fp2 Z/A/B and stripe bytes must match the incumbent evaluator");
                    }
                    println!("FP2_FILL_DIGEST count={count} pack={} witness={name} elide={elide} poison={poison} {full}", t.pack);
                    digests.push(full);
                }
            }
        }
        assert_eq!(digests.len(), INCUMBENT.len());
    }

    #[test]
    #[ignore = "Fp2 fill timing over 30,000 rows; needs about 4 GiB and an otherwise idle test process"]
    fn fp2_packed_fill_nanoseconds_per_row() {
        let (count, nu) = (30_000usize, 15usize);
        let (trace, w) = fp2_trace(count, 0x6a09_e667_f3bc_c908);
        let t = Template::new(OpKind::Fp2Mul, (0..count).collect(), 1 << nu);
        assert_eq!(t.pack, 1);
        let k = t.table.r1cs.k();
        let terms = t.table.gates.iter().map(|g| match g {
            Gate::Input => 0,
            Gate::Linear(x) | Gate::Zero(x) => x.len(),
            Gate::Product(x, y) => x.len() + y.len(),
        }).sum::<usize>();
        let mut z = vec![F128::new(u64::MAX, u64::MAX); (k / 128) << nu];
        let mut a = z.clone();
        let mut b = z.clone();
        let mut fill = || {
            let start = Instant::now();
            let stripe = t.fill(
                &trace,
                &w,
                nu,
                SlotWitnessDest {
                    z: &mut z,
                    a: &mut a,
                    b: &mut b,
                    elide_padding_writes: true,
                    dead_padding_unread: true,
                },
            );
            let ns = start.elapsed().as_nanos() as usize / count;
            flock_core::scratch::give_u8(stripe);
            ns
        };
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for (threads, reps) in [(rayon::current_num_threads(), 7), (1, 3)] {
            let mut samples = (0..reps)
                .map(|_| if threads == 1 { single.install(&mut fill) } else { fill() })
                .collect::<Vec<_>>();
            let warmup = samples.remove(0);
            let listed = samples.clone();
            samples.sort_unstable();
            println!(
                "FP2_FILL_NS_PER_ROW threads={threads} rows={count} width={k} gates={} terms={terms} warmup={warmup} samples={listed:?} min={} median={}",
                t.table.gates.len(),
                samples[0],
                samples[samples.len() / 2]
            );
        }
    }

    #[test]
    fn fused_fp2_registered_proof_reload() {
        use crate::extension::{Context,Element,Fp2};
        use ark_bn254::{Fq,Fq2};
        let build=|coefficient: u64| {
            let b=CircuitBuilder::new(); let ctx=Context::new(&b);
            let x=Fp2::input(&ctx); let y=Fp2::input(&ctx);
            let fixed=Fp2::constant(&ctx,Fq2::new(Fq::from(coefficient),Fq::from(11u64)));
            let result=x.mul(&ctx,&y).mul(&ctx,&fixed);
            let expected=Fp2::input(&ctx); result.assert_equal(&ctx,&expected);
            (CompiledTrace::new(b.build()),x,y,expected,fixed)
        };
        let (c,x,y,expected,fixed)=build(7);
        let xv=Fq2::new(-Fq::from(1u64),Fq::from(5u64));
        let yv=Fq2::new(Fq::from(13u64),-Fq::from(1u64));
        let fv=Fq2::new(Fq::from(7u64),Fq::from(11u64));
        let w=c.populate_witness(|w| { x.populate(w,xv); y.populate(w,yv); expected.populate(w,xv*yv*fv); });
        assert!(c.check(&w));
        let public=c.trace.public.iter().map(|&i|w[i]).collect::<Vec<_>>();
        let expanded=c.expanded_witness(&w);
        let mut rows=c.templates.iter().map(|t|(0..t.operations.len().div_ceil(t.pack))
            .map(|r|t.row(&c.trace,&expanded,r)).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert!(wiring_ok(&c,&rows,&public));
        let changed=c.populate_witness(|w| { x.populate(w,xv+xv); y.populate(w,yv); expected.populate(w,(xv+xv)*yv*fv); });
        let ty=c.templates.iter().position(|t|t.kind==OpKind::Fp2Mul).unwrap();
        rows[ty][0]=c.templates[ty].row(&c.trace,&c.expanded_witness(&changed),0);
        assert!(c.templates[ty].table.satisfies(&rows[ty][0]));
        assert!(!wiring_ok(&c,&rows,&public));
        let mut bad=w.clone(); bad[fixed.wires()[0]]^=1;
        assert!(!c.check(&bad));
        let proof=c.prove(&w); assert!(c.verify(&proof,&public));
        let artifacts=SplitArtifacts::new("fused-fp2");
        std::fs::write(artifacts.path.join("fused-fp2-proof.bin"),&proof).unwrap();
        std::fs::write(artifacts.path.join("fused-fp2-root.bin"),c.circuit.digest()).unwrap();
        std::fs::write(artifacts.path.join("fused-fp2-public.json"),serde_json::to_vec(&public).unwrap()).unwrap();
        drop(c);
        let (c,_,_,_,_)=build(7);
        let root=std::fs::read(artifacts.path.join("fused-fp2-root.bin")).unwrap();
        assert_eq!(root.as_slice(),c.circuit.digest().as_slice());
        let saved=std::fs::read(artifacts.path.join("fused-fp2-proof.bin")).unwrap();
        let public: Vec<u64>=serde_json::from_slice(&std::fs::read(artifacts.path.join("fused-fp2-public.json")).unwrap()).unwrap();
        assert!(c.verify(&saved,&public));
        for i in 0..public.len() { let mut bad=public.clone(); bad[i]^=1; assert!(!c.verify(&saved,&bad)); }
        assert!(!c.verify(&saved,&public[..public.len()-1]));
        let mut extra=public.clone(); extra.push(0); assert!(!c.verify(&saved,&extra));
        let mut corrupt=saved.clone(); let mid=corrupt.len()/2; corrupt[mid]^=1;
        assert!(!c.verify(&corrupt,&public));
        gt_wrong_context_rejections(&c,&saved,&public);
        let (wrong,_,_,_,_)=build(13);
        assert_ne!(wrong.circuit.digest(),c.circuit.digest());
        assert!(!wrong.verify(&saved,&public));
        println!("FUSED_REGISTERED proof_bytes={} public_mutations={} root_rebuild=true coefficient_root_reject=true save_read=true",saved.len(),public.len());
    }

    #[test]
    fn fused_nonresidue_packed_matrix_oracle() {
        use crate::extension::{Context, Element, Fp2};
        use ark_bn254::{Fq, Fq2};
        use ark_ff::{AdditiveGroup, Field};
        // A one-thread pool fills every row in one task: 256-row passes,
        // partial final passes and unused lanes in a later pass.
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for (count, capacity) in [
            (1usize, 16usize),
            (63, 128),
            (64, 128),
            (65, 128),
            (65, 16),
            (255, 256),
            (256, 256),
            (257, 512),
            (513, 512),
        ] {
            let builder = CircuitBuilder::new();
            let ctx = Context::new(&builder);
            let maps = (0..count).map(|_| {
                let x = Fp2::input(&ctx);
                let out = x.nonresidue(&ctx);
                (x, out)
            }).collect::<Vec<_>>();
            let trace = builder.build();
            let mut w = trace.new_witness_filler();
            for (i, (x, _)) in maps.iter().enumerate() {
                // Covers both quotient extremes, (p-1, 0) and (0, p-1).
                let i = i as u64;
                x.populate(&mut w, match i % 3 {
                    0 => Fq2::new(-Fq::from(i + 1), Fq::ZERO),
                    1 => Fq2::new(Fq::ZERO, -Fq::from(i)),
                    _ => Fq2::new(-Fq::ONE, -Fq::from(i)),
                });
            }
            trace.populate_wire_witness(&mut w);
            let ids = trace.ops.iter().enumerate()
                .filter_map(|(i, o)| (o.kind == OpKind::Fp2Nonresidue).then_some(i)).collect::<Vec<_>>();
            assert_eq!(ids.len(), count);
            let t = Template::new(OpKind::Fp2Nonresidue, ids, capacity);
            for row in 0..count.div_ceil(t.pack) {
                assert!(t.table.satisfies(&t.row(&trace, &w, row)));
            }
            let nu = capacity.ilog2() as usize;
            let rows = count.div_ceil(t.pack);
            let compare = |w: &WitnessFiller, elide: bool, poison: usize| {
                compare_fill_mode(&t, &trace, w, nu, elide, elide, poison);
                single.install(|| compare_fill_mode(&t, &trace, w, nu, elide, elide, poison));
                assert_eq!(t.task_rows.lock().unwrap().as_slice(), [rows], "one task covers every row");
            };
            compare(&w, false, 1);
            compare(&w, true, 2);
            // Supplied malformed outputs reach Z/A/B unrepaired in both witness paths.
            let out = &maps[count - 1].1;
            let r0 = integer(&out.c0.0.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>());
            let mut alias = w.clone();
            for (&wire, limb) in out.c0.0.limbs.iter().zip(crate::trace::limbs(r0 + integer(&BASE_MODULUS))) {
                alias[wire] = limb;
            }
            let mut flipped = vec![];
            for wire in [out.wires()[0], out.wires()[7]] {
                let mut bad = w.clone();
                bad[wire] ^= 1;
                flipped.push(bad);
            }
            for bad in flipped.iter().chain([&alias]) {
                compare(bad, false, 2);
                assert!(!t.table.satisfies(&t.row(&trace, bad, (count - 1) / t.pack)));
            }
            println!("NONRESIDUE_PACKED count={count} pack={} rows={rows} capacity={capacity} scalar_ZAB=true \
                single_task_ZAB=true supplied_bad_output_ZAB=true noncanonical_alias_ZAB=true \
                poisoned_destinations=true", t.pack);
        }
    }

    #[test]
    fn fused_nonresidue_registered_proof_reload() {
        use crate::extension::{Context, Element, Fp2};
        use crate::tables::Fp2NonresidueTable;
        use ark_bn254::{Fq, Fq2};
        use ark_ff::Field;
        // Seventeen chained maps at the minimum capacity 16 pack two lanes per row
        // and leave one unused lane. The fixed product keeps the registered m=22 profile.
        let build = |coefficient: u64| {
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let x = Fp2::input(&ctx);
            let fixed = Fp2::constant(&ctx, Fq2::new(Fq::from(coefficient), Fq::from(3u64)));
            let mut y = x.mul(&ctx, &fixed);
            let mut maps = vec![];
            for _ in 0..17 {
                y = y.nonresidue(&ctx);
                maps.push(y.clone());
            }
            let expected = Fp2::input(&ctx);
            y.assert_equal(&ctx, &expected);
            (CompiledTrace::new(b.build()), x, expected, maps)
        };
        let (c, x, expected, maps) = build(7);
        let ty = c.templates.iter().position(|t| t.kind == OpKind::Fp2Nonresidue).unwrap();
        assert_eq!((c.templates[ty].pack, c.counts[ty]), (2, 9));
        let xi = Fq2::new(Fq::from(9u64), Fq::ONE);
        let fv = Fq2::new(Fq::from(7u64), Fq::from(3u64));
        let image = |v: Fq2| (0..17).fold(v * fv, |y, _| y * xi);
        let xv = Fq2::new(-Fq::from(1u64), Fq::from(5u64));
        let w = c.populate_witness(|w| { x.populate(w, xv); expected.populate(w, image(xv)); });
        assert!(c.check(&w));
        let public = c.trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let mut rows = c.templates.iter().map(|t| (0..t.operations.len().div_ceil(t.pack))
            .map(|r| t.row(&c.trace, &expanded, r)).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &public));
        // Copy binding: a locally valid row from another witness.
        let changed = c.populate_witness(|w| { x.populate(w, xv + xv); expected.populate(w, image(xv + xv)); });
        let original = rows[ty][0].clone();
        rows[ty][0] = c.templates[ty].row(&c.trace, &c.expanded_witness(&changed), 0);
        assert!(c.templates[ty].table.satisfies(&rows[ty][0]));
        assert!(!wiring_ok(&c, &rows, &public));
        // Packed lanes: exchanging two valid lanes keeps the row valid but breaks copy binding.
        let k = c.templates[ty].base_k;
        let mut swapped = original.clone();
        let (left, right) = swapped.split_at_mut(k);
        left.swap_with_slice(&mut right[..k]);
        assert!(c.templates[ty].table.satisfies(&swapped));
        rows[ty][0] = swapped;
        assert!(!wiring_ok(&c, &rows, &public));
        rows[ty][0] = original;
        assert!(wiring_ok(&c, &rows, &public));
        // Forged producer outputs are retained; only descendants are rehinted.
        let producer = c.trace.ops.iter().position(|o| o.outputs == maps[0].wires()).unwrap();
        let p = integer(&BASE_MODULUS);
        let r0 = integer(&maps[0].c0.0.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>());
        for (name, forged) in [("wrong", (&r0 + 1u32) % &p), ("alias", &r0 + &p)] {
            let mut bad = w.clone();
            for (&wire, limb) in maps[0].c0.0.limbs.iter().zip(crate::trace::limbs(forged)) {
                bad[wire] = limb;
            }
            for op in &c.trace.ops[producer + 1..] {
                if op.kind == OpKind::Fp2Nonresidue {
                    let v = op.inputs.iter().map(|&i| bad[i]).collect::<Vec<_>>();
                    for (&wire, value) in op.outputs.iter().zip(Fp2NonresidueTable::evaluate(&v)) {
                        bad[wire] = value;
                    }
                } else {
                    assert!(op.outputs.is_empty(), "every descendant is rehinted");
                }
            }
            for (&wire, &value) in expected.wires().iter().zip(&maps[16].wires()) { bad[wire] = bad[value]; }
            assert!(!c.check(&bad), "{name}");
            let bad = c.expanded_witness(&bad);
            let t = &c.templates[ty];
            assert!(!t.table.satisfies(&t.row(&c.trace, &bad, 0)), "{name} producer row");
            let valid_rows = (1..c.counts[ty]).filter(|&r| t.table.satisfies(&t.row(&c.trace, &bad, r))).count();
            assert_eq!(valid_rows, c.counts[ty] - 1, "{name}: only the producer row fails");
        }
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        let artifacts = SplitArtifacts::new("fused-nonresidue");
        std::fs::write(artifacts.path.join("fused-nonresidue-proof.bin"), &proof).unwrap();
        std::fs::write(artifacts.path.join("fused-nonresidue-root.bin"), c.circuit.digest()).unwrap();
        drop(c);
        let (c, _, _, _) = build(7);
        let root = std::fs::read(artifacts.path.join("fused-nonresidue-root.bin")).unwrap();
        assert_eq!(root.as_slice(), c.circuit.digest().as_slice());
        let saved = std::fs::read(artifacts.path.join("fused-nonresidue-proof.bin")).unwrap();
        assert!(c.verify(&saved, &public));
        for i in 0..public.len() {
            let mut bad = public.clone();
            bad[i] ^= 1;
            assert!(!c.verify(&saved, &bad));
        }
        let mut corrupt = saved.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        let (wrong, _, _, _) = build(13);
        assert_ne!(wrong.circuit.digest(), c.circuit.digest());
        assert!(!wrong.verify(&saved, &public));
        println!("NONRESIDUE_REGISTERED proof_bytes={} public_mutations={} pack=2 lane_swap_reject=true \
            forged_producer_retained=true root_rebuild=true coefficient_root_reject=true", saved.len(), public.len());
    }

    #[test]
    fn toom_linear_packed_matrix_oracle() {
        use crate::extension::{Context, Element, Fp6};
        use ark_bn254::{Fq, Fq2, Fq6};
        use ark_ff::Field;
        // A one-thread pool fills every row in one task: 256-row passes,
        // partial final passes and unused lanes in a later pass.
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for (count, capacity) in [
            (1usize, 16usize),
            (63, 128),
            (64, 128),
            (65, 128),
            (65, 16),
            (255, 256),
            (256, 256),
            (257, 512),
            (513, 512),
        ] {
            let builder = CircuitBuilder::new();
            let ctx = Context::new(&builder);
            let fixed = Fp6::input(&ctx);
            let products = (0..count).map(|_| {
                let x = Fp6::input(&ctx);
                let out = x.mul(&ctx, &fixed);
                (x, out)
            }).collect::<Vec<_>>();
            let trace = builder.build();
            let mut w = trace.new_witness_filler();
            let m = -Fq::ONE;
            fixed.populate(&mut w, Fq6::new(Fq2::new(m, m), Fq2::new(m, m), Fq2::new(m, m)));
            for (i, (x, _)) in products.iter().enumerate() {
                let i = i as u64;
                x.populate(&mut w, Fq6::new(Fq2::new(-Fq::from(i + 1), Fq::from(i)),
                    Fq2::new(m, Fq::from(3 * i)), Fq2::new(Fq::from(i * i), m)));
            }
            trace.populate_wire_witness(&mut w);
            for kind in [OpKind::Fp6Evaluate, OpKind::Fp6Interpolate] {
                let ids = trace.ops.iter().enumerate()
                    .filter_map(|(i, o)| (o.kind == kind).then_some(i)).collect::<Vec<_>>();
                assert_eq!(ids.len(), count + usize::from(kind == OpKind::Fp6Evaluate));
                let t = Template::new(kind, ids.clone(), capacity);
                let rows = ids.len().div_ceil(t.pack);
                for row in 0..rows {
                    assert!(t.table.satisfies(&t.row(&trace, &w, row)));
                }
                let nu = capacity.ilog2() as usize;
                let compare = |w: &WitnessFiller, elide: bool, poison: usize| {
                    compare_fill_mode(&t, &trace, w, nu, elide, elide, poison);
                    single.install(|| compare_fill_mode(&t, &trace, w, nu, elide, elide, poison));
                    assert_eq!(t.task_rows.lock().unwrap().as_slice(), [rows], "one task covers every row");
                };
                compare(&w, false, 1);
                compare(&w, true, 2);
                // Supplied malformed outputs of the last operation reach Z/A/B unrepaired.
                let last = &trace.ops[*ids.last().unwrap()];
                let r0 = integer(&last.outputs[..4].iter().map(|&i| w[i]).collect::<Vec<_>>());
                let mut alias = w.clone();
                for (&wire, limb) in last.outputs[..4].iter().zip(crate::trace::limbs(r0 + integer(&BASE_MODULUS))) {
                    alias[wire] = limb;
                }
                let mut forged = vec![alias];
                for wire in [last.outputs[0], last.outputs[23]] {
                    let mut bad = w.clone();
                    bad[wire] ^= 1;
                    forged.push(bad);
                }
                for bad in &forged {
                    compare(bad, false, 2);
                    assert!(!t.table.satisfies(&t.row(&trace, bad, (ids.len() - 1) / t.pack)));
                }
                println!("TOOM_PACKED kind={kind:?} count={} pack={} rows={rows} capacity={capacity} scalar_ZAB=true \
                    single_task_ZAB=true supplied_bad_output_ZAB=true noncanonical_alias_ZAB=true \
                    poisoned_destinations=true", ids.len(), t.pack);
            }
        }
    }

    #[test]
    fn toom_product_registered_proof_reload() {
        use crate::extension::{Context, Element, Fp6};
        use ark_bn254::{Fq, Fq2, Fq6};
        use ark_ff::Field;
        let factor = |coefficient: u64| Fq6::new(Fq2::new(Fq::from(coefficient), Fq::from(3u64)),
            Fq2::ONE, Fq2::new(Fq::from(5u64), -Fq::ONE));
        // Two chained Fp6 products; the fixed factor keeps the registered m=22 profile.
        let build = |coefficient: u64| {
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let x = Fp6::input(&ctx);
            let y = Fp6::input(&ctx);
            let first = x.mul(&ctx, &y);
            let out = first.mul(&ctx, &Fp6::constant(&ctx, factor(coefficient)));
            let expected = Fp6::input(&ctx);
            out.assert_equal(&ctx, &expected);
            (CompiledTrace::new(b.build()), x, y, expected, first, out)
        };
        let (c, x, y, expected, first, out) = build(7);
        let ty = c.templates.iter().position(|t| t.kind == OpKind::Fp6Interpolate).unwrap();
        let te = c.templates.iter().position(|t| t.kind == OpKind::Fp6Evaluate).unwrap();
        assert_eq!((c.counts[ty], c.counts[te]), (2, 3));
        let q = |a: u64, b: u64| Fq2::new(-Fq::from(a), Fq::from(b));
        let (xv, yv) = (Fq6::new(q(1, 2), q(3, 4), q(5, 6)), Fq6::new(q(7, 8), q(9, 10), q(11, 12)));
        let w = c.populate_witness(|w| { x.populate(w, xv); y.populate(w, yv); expected.populate(w, xv * yv * factor(7)); });
        assert!(c.check(&w));
        let public = c.trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let mut rows = c.templates.iter().map(|t| (0..t.operations.len().div_ceil(t.pack))
            .map(|r| t.row(&c.trace, &expanded, r)).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &public));
        // Copy binding: a locally valid row from another witness.
        let changed = c.populate_witness(|w| { x.populate(w, xv + xv); y.populate(w, yv); expected.populate(w, (xv + xv) * yv * factor(7)); });
        for t in [ty, te] {
            let original = rows[t][0].clone();
            rows[t][0] = c.templates[t].row(&c.trace, &c.expanded_witness(&changed), 0);
            assert!(c.templates[t].table.satisfies(&rows[t][0]));
            assert!(!wiring_ok(&c, &rows, &public));
            rows[t][0] = original;
            assert!(wiring_ok(&c, &rows, &public));
        }
        // Forged producer outputs are retained; only descendants are rehinted.
        let producer = c.trace.ops.iter().position(|o| o.outputs == first.wires()).unwrap();
        assert_eq!(c.trace.ops[producer].kind, OpKind::Fp6Interpolate);
        let p = integer(&BASE_MODULUS);
        let r0 = integer(&first.c0.c0.0.limbs.iter().map(|&i| w[i]).collect::<Vec<_>>());
        for (name, forged) in [("wrong", (&r0 + 1u32) % &p), ("alias", &r0 + &p)] {
            let mut bad = w.clone();
            for (&wire, limb) in first.c0.c0.0.limbs.iter().zip(crate::trace::limbs(forged)) {
                bad[wire] = limb;
            }
            let retained = bad[first.c0.c0.0.limbs[0]];
            let suffix = Trace { values: vec![], public: vec![], ops: c.trace.ops[producer + 1..].to_vec() };
            suffix.populate_wire_witness(&mut bad);
            assert_eq!(bad[first.c0.c0.0.limbs[0]], retained, "{name}: forgery retained");
            for (&wire, &value) in expected.wires().iter().zip(&out.wires()) { bad[wire] = bad[value]; }
            assert!(!c.check(&bad), "{name}");
            let bad = c.expanded_witness(&bad);
            let t = &c.templates[ty];
            assert!(!t.table.satisfies(&t.row(&c.trace, &bad, 0)), "{name} producer row");
            assert!(t.table.satisfies(&t.row(&c.trace, &bad, 1)), "{name} rehinted product row");
            // The evaluation consuming the forgery accepts a canonical value and rejects the alias.
            let e = &c.templates[te];
            let consumer = e.operations.iter().position(|&i| c.trace.ops[i].inputs[..4] == first.c0.c0.0.limbs[..]).unwrap();
            let valid = (0..c.counts[te]).filter(|&r| e.table.satisfies(&e.row(&c.trace, &bad, r))).count();
            assert_eq!(valid, c.counts[te] - usize::from(name == "alias"), "{name} evaluation rows");
            assert_eq!(e.table.satisfies(&e.row(&c.trace, &bad, consumer / e.pack)), name == "wrong");
        }
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        let artifacts = SplitArtifacts::new("toom-fp6");
        std::fs::write(artifacts.path.join("toom-fp6-proof.bin"), &proof).unwrap();
        std::fs::write(artifacts.path.join("toom-fp6-root.bin"), c.circuit.digest()).unwrap();
        drop(c);
        let (c, _, _, _, _, _) = build(7);
        let root = std::fs::read(artifacts.path.join("toom-fp6-root.bin")).unwrap();
        assert_eq!(root.as_slice(), c.circuit.digest().as_slice());
        let saved = std::fs::read(artifacts.path.join("toom-fp6-proof.bin")).unwrap();
        assert!(c.verify(&saved, &public));
        for i in 0..public.len() {
            let mut bad = public.clone();
            bad[i] ^= 1;
            assert!(!c.verify(&saved, &bad));
        }
        let mut corrupt = saved.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        let (wrong, _, _, _, _, _) = build(13);
        assert_ne!(wrong.circuit.digest(), c.circuit.digest());
        assert!(!wrong.verify(&saved, &public));
        println!("TOOM_REGISTERED proof_bytes={} public_mutations={} m={} forged_producer_retained=true \
            root_rebuild=true coefficient_root_reject=true", saved.len(), public.len(), c.params.m);
    }

    #[test]
    fn cyclotomic_linear_packed_matrix_oracle() {
        use crate::extension::{Context, Element, Fp12};
        use ark_bn254::{Fq, Fq2, Fq6, Fq12};
        use ark_ff::Field;
        // Squares per kind: three sum rows, two output rows, one ξ output row.
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for (count, capacity) in [(1usize, 16usize), (85, 128), (86, 64), (255, 256), (256, 256), (257, 512), (257, 128)] {
            let builder = CircuitBuilder::new();
            let ctx = Context::new(&builder);
            let inputs = (0..count).map(|_| {
                let x = Fp12::input(&ctx);
                crate::pairing::cyclotomic_square(&ctx, &x);
                x
            }).collect::<Vec<_>>();
            let trace = builder.build();
            let mut w = trace.new_witness_filler();
            let m = -Fq::ONE;
            for (i, x) in inputs.iter().enumerate() {
                let i = i as u64;
                let (a, b, d) = (Fq2::new(-Fq::from(i + 1), Fq::from(i)), Fq2::new(m, Fq::from(3 * i)), Fq2::new(Fq::from(i * i), m));
                x.populate(&mut w, Fq12::new(Fq6::new(a, b, d), Fq6::new(d, a, b)));
            }
            trace.populate_wire_witness(&mut w);
            for (kind, per) in [(OpKind::CyclotomicSums, 3), (OpKind::CyclotomicOutputs, 2), (OpKind::CyclotomicOutputsXi, 1)] {
                let ids = trace.ops.iter().enumerate()
                    .filter_map(|(i, o)| (o.kind == kind).then_some(i)).collect::<Vec<_>>();
                assert_eq!(ids.len(), per * count);
                let t = Template::new(kind, ids.clone(), capacity);
                let rows = ids.len().div_ceil(t.pack);
                for row in 0..rows {
                    assert!(t.table.satisfies(&t.row(&trace, &w, row)));
                }
                let nu = capacity.ilog2() as usize;
                let compare = |w: &WitnessFiller, elide: bool, poison: usize| {
                    compare_fill_mode(&t, &trace, w, nu, elide, elide, poison);
                    single.install(|| compare_fill_mode(&t, &trace, w, nu, elide, elide, poison));
                    assert_eq!(t.task_rows.lock().unwrap().as_slice(), [rows], "one task covers every row");
                };
                compare(&w, false, 1);
                compare(&w, true, 2);
                // Supplied malformed outputs of the last operation reach Z/A/B unrepaired.
                let last = &trace.ops[*ids.last().unwrap()];
                let r0 = integer(&last.outputs[..4].iter().map(|&i| w[i]).collect::<Vec<_>>());
                let mut alias = w.clone();
                for (&wire, limb) in last.outputs[..4].iter().zip(crate::trace::limbs(r0 + integer(&BASE_MODULUS))) {
                    alias[wire] = limb;
                }
                let mut forged = vec![alias];
                for wire in [last.outputs[0], last.outputs[15]] {
                    let mut bad = w.clone();
                    bad[wire] ^= 1;
                    forged.push(bad);
                }
                for bad in &forged {
                    compare(bad, false, 2);
                    assert!(!t.table.satisfies(&t.row(&trace, bad, (ids.len() - 1) / t.pack)));
                }
                println!("CYCLOTOMIC_PACKED kind={kind:?} count={} pack={} rows={rows} capacity={capacity} scalar_ZAB=true \
                    single_task_ZAB=true supplied_bad_output_ZAB=true noncanonical_alias_ZAB=true \
                    poisoned_destinations=true", ids.len(), t.pack);
            }
        }
    }

    #[test]
    fn cyclotomic_square_registered_proof_reload() {
        use crate::extension::{Context, Element, Fp12};
        use ark_bn254::{Fq, Fq2, Fq6, Fq12};
        use ark_ff::Field;
        // Chained Granger–Scott squares of an unconstrained input; the relations
        // are exact for any canonical input, so no membership check is needed here.
        let build = |squares: usize| {
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let x = Fp12::input(&ctx);
            let mut values = vec![x.clone()];
            for _ in 0..squares {
                values.push(crate::pairing::cyclotomic_square(&ctx, values.last().unwrap()));
            }
            let expected = Fp12::input(&ctx);
            values.last().unwrap().assert_equal(&ctx, &expected);
            (CompiledTrace::new(b.build()), x, expected, values)
        };
        let (c, x, expected, values) = build(2);
        let kinds = [OpKind::CyclotomicSums, OpKind::CyclotomicOutputs, OpKind::CyclotomicOutputsXi];
        let at = |kind| c.templates.iter().position(|t| t.kind == kind).unwrap();
        assert_eq!(kinds.map(|k| c.counts[at(k)]), [6, 4, 2]);
        // A unitary element g^(q^6 - 1) times its q^2 Frobenius lies in the cyclotomic subgroup.
        let q = |a: u64, b: u64| Fq2::new(-Fq::from(a), Fq::from(b));
        let g = Fq12::new(Fq6::new(q(1, 2), q(3, 4), q(5, 6)), Fq6::new(q(7, 8), q(9, 10), q(11, 12)));
        let unitary = { let mut h = g; h.conjugate_in_place(); h * g.inverse().unwrap() };
        let xv = unitary.frobenius_map(2) * unitary;
        let w = c.populate_witness(|w| { x.populate(w, xv); expected.populate(w, xv.square().square()); });
        assert!(c.check(&w));
        assert_eq!(values[1].read(&w), xv.square());
        let public = c.trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let mut rows = c.templates.iter().map(|t| (0..t.operations.len().div_ceil(t.pack))
            .map(|r| t.row(&c.trace, &expanded, r)).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert!(wiring_ok(&c, &rows, &public));
        // Copy binding: a locally valid row from another witness.
        let changed = c.populate_witness(|w| { x.populate(w, xv.square()); expected.populate(w, xv.square().square().square()); });
        for t in kinds.map(at) {
            let original = rows[t][0].clone();
            rows[t][0] = c.templates[t].row(&c.trace, &c.expanded_witness(&changed), 0);
            assert!(c.templates[t].table.satisfies(&rows[t][0]));
            assert!(!wiring_ok(&c, &rows, &public));
            rows[t][0] = original;
            assert!(wiring_ok(&c, &rows, &public));
        }
        // Forged producer outputs are retained; only descendants are rehinted.
        let first = &values[1].c0.c0.c0.0.limbs;
        let producer = c.trace.ops.iter().position(|o| o.outputs.starts_with(first)).unwrap();
        assert_eq!(c.trace.ops[producer].kind, OpKind::CyclotomicOutputs);
        let p = integer(&BASE_MODULUS);
        let r0 = integer(&first.iter().map(|&i| w[i]).collect::<Vec<_>>());
        let (to, ts) = (at(OpKind::CyclotomicOutputs), at(OpKind::CyclotomicSums));
        for (name, forged) in [("wrong", (&r0 + 1u32) % &p), ("alias", &r0 + &p)] {
            let mut bad = w.clone();
            for (&wire, limb) in first.iter().zip(crate::trace::limbs(forged)) {
                bad[wire] = limb;
            }
            let retained = bad[first[0]];
            let suffix = Trace { values: vec![], public: vec![], ops: c.trace.ops[producer + 1..].to_vec() };
            suffix.populate_wire_witness(&mut bad);
            assert_eq!(bad[first[0]], retained, "{name}: forgery retained");
            for (&wire, &value) in expected.wires().iter().zip(&values[2].wires()) { bad[wire] = bad[value]; }
            assert!(!c.check(&bad), "{name}");
            let bad = c.expanded_witness(&bad);
            let t = &c.templates[to];
            assert!(!t.table.satisfies(&t.row(&c.trace, &bad, 0)), "{name} producer row");
            for r in 1..c.counts[to] {
                // Rehinted rows hold; a direct consumer still rejects the non-canonical alias.
                let consumes = c.trace.ops[t.operations[r]].inputs.contains(&first[0]);
                assert_eq!(t.table.satisfies(&t.row(&c.trace, &bad, r)), !(consumes && name == "alias"), "{name} output row {r}");
            }
            // The sum row consuming the forgery accepts a canonical value and rejects the alias.
            let s = &c.templates[ts];
            let consumer = s.operations.iter().position(|&i| c.trace.ops[i].inputs[..4] == first[..]).unwrap();
            let valid = (0..c.counts[ts]).filter(|&r| s.table.satisfies(&s.row(&c.trace, &bad, r))).count();
            assert_eq!(valid, c.counts[ts] - usize::from(name == "alias"), "{name} sum rows");
            assert_eq!(s.table.satisfies(&s.row(&c.trace, &bad, consumer / s.pack)), name == "wrong");
        }
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        let artifacts = SplitArtifacts::new("cyclotomic-square");
        std::fs::write(artifacts.path.join("cyclotomic-square-proof.bin"), &proof).unwrap();
        std::fs::write(artifacts.path.join("cyclotomic-square-root.bin"), c.circuit.digest()).unwrap();
        drop(c);
        let (c, _, _, _) = build(2);
        let root = std::fs::read(artifacts.path.join("cyclotomic-square-root.bin")).unwrap();
        assert_eq!(root.as_slice(), c.circuit.digest().as_slice());
        let saved = std::fs::read(artifacts.path.join("cyclotomic-square-proof.bin")).unwrap();
        assert!(c.verify(&saved, &public));
        for i in 0..public.len() {
            let mut bad = public.clone();
            bad[i] ^= 1;
            assert!(!c.verify(&saved, &bad));
        }
        let mut corrupt = saved.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        let (wrong, _, _, _) = build(3);
        assert_ne!(wrong.circuit.digest(), c.circuit.digest());
        assert!(!wrong.verify(&saved, &public));
        println!("CYCLOTOMIC_REGISTERED proof_bytes={} public_mutations={} m={} forged_producer_retained=true \
            root_rebuild=true shape_root_reject=true", saved.len(), public.len(), c.params.m);
    }

    struct SplitArtifacts { path: std::path::PathBuf, owned: bool }
    impl SplitArtifacts {
        fn new(name: &str) -> Self {
            let retained = std::env::var_os("SNARKPACK_PRIMITIVE_ARTIFACT_DIR");
            let owned = retained.is_none();
            let path = retained.map(std::path::PathBuf::from).unwrap_or_else(|| {
                let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
                std::env::temp_dir().join(format!("flock-{name}-{}-{stamp}", std::process::id()))
            });
            std::fs::create_dir_all(&path).unwrap();
            Self { path, owned }
        }
    }
    impl Drop for SplitArtifacts {
        fn drop(&mut self) { if self.owned { std::fs::remove_dir_all(&self.path).unwrap(); } }
    }

    #[test]
    fn scalar_split_integer_and_registered_attacks() {
        use crate::trace::SCALAR_SPLIT_D;
        use num_bigint::BigUint as N;
        let d = N::from(SCALAR_SPLIT_D);
        let modulus = integer(&crate::SCALAR_MODULUS);
        assert!(d > (N::from(1u32) << 126usize));
        assert!(d < (N::from(1u32) << 127usize));
        assert!(modulus < (&d << 128usize));
        let limbs = |n: &N| { let mut v = n.to_u64_digits(); v.resize(4, 0); v };
        let table = WordTable::new(WordKind::ScalarSplit);
        assert_eq!((table.inputs, table.outputs), (4, 8));
        let check = |a: &N, q: &N, rem: &N| {
            let mut output = limbs(q); output.extend(limbs(rem));
            table.table.satisfies(&table.witness(&limbs(a), &output))
        };
        let mut values = vec![N::from(0u32), N::from(1u32), &d-1u32, d.clone(), &d+1u32,
            &modulus-1u32, N::from(1u32)<<253];
        for bit in 0usize..128 {
            let n: N = N::from(1u32) << bit;
            values.push(n.clone());
            assert_eq!(check(&n, &N::from(0u32), &n), n < d);
            let product = &n * &d;
            assert_eq!(check(&product, &n, &N::from(0u32)), product < modulus);
        }
        for a in values {
            let q = &a / &d; let rem = &a % &d;
            assert!(check(&a, &q, &rem));
            assert!(!check(&a, &(&q+1u32), &rem));
            assert!(!check(&a, &q, &(&rem+1u32)));
            if q != N::from(0u32) {
                assert!(!check(&a, &(&q-1u32), &(&rem+&d)), "same integer, nonunique remainder alias");
            }
        }
        assert!(!check(&modulus, &(&modulus / &d), &(&modulus % &d)), "Fr alias");
        assert!(!check(&d, &N::from(0u32), &d), "remainder d");
        assert!(!check(&N::from(0u32), &(N::from(1u32)<<128), &N::from(0u32)), "quotient high half");
        assert!(!check(&N::from(0u32), &N::from(0u32), &(N::from(1u32)<<128)), "remainder high half");
        let wrapped = &modulus + 7u32;
        assert!(!check(&N::from(7u32), &(&wrapped / &d), &(&wrapped % &d)), "Fr modular wrap");
        let max = (N::from(1u32)<<256)-1u32;
        assert!(!check(&N::from(0u32), &max, &max), "integer overflow");

        let b = CircuitBuilder::new();
        let input = BigUint::new_inout(&b, 4);
        let (q, rem) = input.scalar_split(&b);
        let expected = BigUint::new_inout(&b, 8);
        for (&a, &e) in q.limbs.iter().chain(&rem.limbs).zip(&expected.limbs) { b.assert_eq("split output", a, e); }
        let fixed = BigUint { limbs: vec![b.add_constant_64(7), b.add_constant_64(0), b.add_constant_64(0), b.add_constant_64(0)] };
        fixed.scalar_split(&b);
        // Linked arithmetic consumer gives an existing registered Fast proof geometry.
        PrimeField::new(&b, BASE_MODULUS).mul(&b, &input, &fixed);
        let c = CompiledTrace::new(b.build());
        let w = c.populate_witness(|w| {
            input.populate_limbs(w, &[7, 0, 0, 0]);
            expected.populate_limbs(w, &[0, 0, 0, 0, 7, 0, 0, 0]);
        });
        let public = c.trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let expanded = c.expanded_witness(&w);
        let index = c.templates.iter().position(|t| t.kind == OpKind::Word(WordKind::ScalarSplit)).unwrap();
        let t = &c.templates[index];
        assert_eq!(t.ports.len(), 12);
        compare_fill(t, &c.trace, &expanded, c.registry.nu());
        let rows_for = |w: &WitnessFiller| c.templates.iter().map(|t| (0..t.operations.len().div_ceil(t.pack))
            .map(|r| t.row(&c.trace, w, r)).collect::<Vec<_>>()).collect::<Vec<_>>();
        let rows = rows_for(&expanded);
        assert!(wiring_ok(&c, &rows, &public));
        for &wire in q.limbs.iter().chain(&rem.limbs) {
            let mut bad = expanded.clone(); bad[wire] ^= 1;
            assert!(!t.table.satisfies(&t.row(&c.trace, &bad, 0)));
            compare_fill(t, &c.trace, &bad, c.registry.nu());
        }
        for bit in [64, 4*128+64, 8*128+64, t.table.one, t.table.r1cs.useful_bits] {
            let mut bad = rows[index][0].clone(); bad[bit] ^= true;
            assert!(!t.table.satisfies(&bad));
        }
        let mut changed = expanded.clone(); changed[input.limbs[0]] = 8;
        c.trace.populate_wire_witness(&mut changed);
        let mut transplanted = rows.clone(); transplanted[index][0] = t.row(&c.trace, &changed, 0);
        assert!(t.table.satisfies(&transplanted[index][0]));
        assert!(!wiring_ok(&c, &transplanted, &public));
        changed = expanded.clone(); changed[fixed.limbs[0]] = 8;
        c.trace.populate_wire_witness(&mut changed);
        assert!(!wiring_ok(&c, &rows_for(&changed), &public));
        let mut wrong_public = public.clone(); wrong_public[0] ^= 1;
        assert!(!wiring_ok(&c, &rows, &wrong_public));
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        assert!(!c.verify(&proof, &wrong_public));
        gt_wrong_context_rejections(&c, &proof, &public);
        let artifacts = SplitArtifacts::new("scalar-split");
        let path = artifacts.path.join("scalar-split-proof.bin");
        std::fs::write(&path, &proof).unwrap();
        assert!(c.verify(&std::fs::read(path).unwrap(), &public));
        // Force packed lanes and an incomplete final pack through actual Z/A/B generation.
        let packed_builder = CircuitBuilder::new();
        let mut packed_inputs = Vec::new();
        for _ in 0..65 {
            let a = BigUint::new_witness(&packed_builder, 4);
            a.scalar_split(&packed_builder);
            packed_inputs.push(a);
        }
        let packed_trace = packed_builder.build();
        let mut packed_w = packed_trace.new_witness_filler();
        for (i, a) in packed_inputs.iter().enumerate() { a.populate_limbs(&mut packed_w, &[i as u64, 0, 0, 0]); }
        packed_trace.populate_wire_witness(&mut packed_w);
        let packed = Template::new(OpKind::Word(WordKind::ScalarSplit), (0..65).collect(), 16);
        assert_eq!(packed.pack, 8);
        compare_fill(&packed, &packed_trace, &packed_w, 4);
        println!("SCALAR_SPLIT integer_boundaries=true all128=true alias_wrap_highhalf=reject actual_AB_poison=true packed8_incomplete=true copy_fixed_public_root=reject proof_reload=true");
    }

    fn joint_split_primitive_circuit() -> (CompiledTrace, [crate::extension::Fp12; 2], [BigUint; 2], crate::extension::Fp12) {
        use crate::extension::{Context, Element, Fp12};
        use crate::snarkpack::target::Gt;
        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let raw = [Fp12::input(&ctx), Fp12::input(&ctx)];
        let bases = [Gt::checked(&ctx, &raw[0]), Gt::checked(&ctx, &raw[1])];
        let scalars = [BigUint::new_inout(&b, 4), BigUint::new_inout(&b, 4)];
        let result = Gt::pow_product2(&ctx, &bases[0], &scalars[0], &bases[1], &scalars[1]);
        let expected = Fp12::input(&ctx);
        result.value().assert_equal(&ctx, &expected);
        let trace = b.build();
        let geometry = Geometry::for_trace(&trace);
        let variable = 24 * (geometry.padded_bits as u64 / 8)
            + 512 * geometry.committed_words as u64 + 1024 * geometry.copy_cells as u64 + (8u64 << 30);
        let required = variable * 6 / 5 + (8u64 << 30);
        let available = std::fs::read_to_string("/proc/meminfo").unwrap().lines()
            .find_map(|l| l.strip_prefix("MemAvailable:").map(|v| v.split_whitespace().next().unwrap().parse::<u64>().unwrap()*1024)).unwrap();
        assert!(available >= required, "joint primitive resource reserve");
        (CompiledTrace::new(trace), raw, scalars, expected)
    }

    #[test]
    #[ignore = "complete joint GT primitive proof; shared remote lock and memory reserve required"]
    fn joint_split_registered_proof_reload() {
        use crate::extension::Element;
        use ark_bn254::{Bn254, Fr, G1Affine, G2Affine};
        use ark_ec::{AffineRepr, pairing::Pairing};
        use ark_ff::{Field, PrimeField, AdditiveGroup};
        let (c, raw, scalars, expected) = joint_split_primitive_circuit();
        let prime = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let other = prime.pow([17]);
        let av = -Fr::ONE;
        let bv = Fr::from(2u64).pow([253]);
        let w = c.populate_witness(|w| {
            raw[0].populate(w, prime); raw[1].populate(w, other);
            scalars[0].populate_limbs(w, &av.into_bigint().0);
            scalars[1].populate_limbs(w, &bv.into_bigint().0);
            expected.populate(w, prime.pow(av.into_bigint()) * other.pow(bv.into_bigint()));
        });
        let public = c.trace.public.iter().map(|&i| w[i]).collect::<Vec<_>>();
        let d = Fr::from(crate::trace::SCALAR_SPLIT_D);
        let boundaries = [Fr::ZERO, Fr::ONE, -Fr::ONE, Fr::from(2u64).pow([253]), d-Fr::ONE, d, d+Fr::ONE];
        for (i, av) in boundaries.iter().enumerate() {
            let bv = boundaries[(i+3)%boundaries.len()];
            let (left, right) = match i % 5 {
                0 => (ark_bn254::Fq12::ONE, prime),
                1 => (prime, ark_bn254::Fq12::ONE),
                2 => (prime, prime),
                3 => (prime, prime.inverse().unwrap()),
                _ => (prime, other),
            };
            let boundary_w = c.populate_witness(|w| {
                raw[0].populate(w, left); raw[1].populate(w, right);
                scalars[0].populate_limbs(w, &av.into_bigint().0);
                scalars[1].populate_limbs(w, &bv.into_bigint().0);
                expected.populate(w, left.pow(av.into_bigint()) * right.pow(bv.into_bigint()));
            });
            let boundary_public = c.trace.public.iter().map(|&i| boundary_w[i]).collect::<Vec<_>>();
            let boundary_proof = c.prove(&boundary_w);
            assert!(c.verify(&boundary_proof, &boundary_public));
            println!("JOINT_BOUNDARY_PROOF case={i} accepted=true");
        }
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        let artifacts = SplitArtifacts::new("joint-split");
        std::fs::write(artifacts.path.join("joint-split-proof.bin"), &proof).unwrap();
        std::fs::write(artifacts.path.join("joint-split-root.bin"), c.circuit.digest()).unwrap();
        std::fs::write(artifacts.path.join("joint-split-public.json"), serde_json::to_vec(&public).unwrap()).unwrap();
        drop(w); drop(c);
        let (c, _, _, _) = joint_split_primitive_circuit();
        let root = std::fs::read(artifacts.path.join("joint-split-root.bin")).unwrap();
        assert_eq!(root.as_slice(), c.circuit.digest().as_slice());
        let saved = std::fs::read(artifacts.path.join("joint-split-proof.bin")).unwrap();
        let public: Vec<u64> = serde_json::from_slice(&std::fs::read(artifacts.path.join("joint-split-public.json")).unwrap()).unwrap();
        assert!(c.verify(&saved, &public));
        for i in (104..152).step_by(4).chain([0, 48, 96, 100]) {
            let mut bad = public.clone(); bad[i] ^= 1;
            assert!(!c.verify(&saved, &bad));
        }
        assert!(!c.verify(&saved, &public[..151]));
        let mut corrupt = saved.clone(); let mid = corrupt.len()/2; corrupt[mid] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        gt_wrong_context_rejections(&c, &saved, &public);
        println!("JOINT_REGISTERED proof_reload=true rebuilt_root=true full_Fr_r_minus_1_topbit=true native_public_coefficients=12 bytes={}", saved.len());
    }

    #[test]
    fn fill_without_stripe_and_direct_q_lincheck_match_stripe() {
        use crate::extension::{Context, Element, Fp6};
        use ark_bn254::{Fq, Fq2, Fq6};
        use flock_core::{
            challenger::Challenger,
            lincheck::{
                LincheckCircuit, LincheckGrinding, QuirkyPoint, SkipPoint, UnionLincheckSlot,
                prove_union_capture_z_vec_with_grinding, union_bitbank_fold,
            },
            zerocheck::K_SKIP,
        };

        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let fq = PrimeField::new(&b, BASE_MODULUS);
        let x_fp6 = Fp6::input(&ctx);
        let y_fp6 = Fp6::input(&ctx);
        let prod = x_fp6.mul(&ctx, &y_fp6);
        let nr = prod.c0.nonresidue(&ctx);
        let _ = fq.mul(&b, &nr.c0.0, &nr.c1.0);
        let c = CompiledTrace::new(b.build());
        let w = c.populate_witness(|w| {
            x_fp6.populate(
                w,
                Fq6::new(
                    Fq2::new(Fq::from(3u64), Fq::from(5u64)),
                    Fq2::new(Fq::from(7u64), Fq::from(11u64)),
                    Fq2::new(Fq::from(13u64), Fq::from(17u64)),
                ),
            );
            y_fp6.populate(
                w,
                Fq6::new(
                    Fq2::new(Fq::from(19u64), Fq::from(23u64)),
                    Fq2::new(Fq::from(29u64), Fq::from(31u64)),
                    Fq2::new(Fq::from(37u64), Fq::from(41u64)),
                ),
            );
        });
        let expanded = c.expanded_witness(&w);
        let union = UnionInstance::new(&c.registry, c.counts.clone());
        let nu = c.registry.nu();
        let poison = F128::new(0xdeadbeefcafebabe, 0x0123456789abcdef);

        let mut z_with = vec![poison; union.packed_len()];
        let mut a_with = z_with.clone();
        let mut b_with = z_with.clone();
        let mut stripes = Vec::new();
        for (t, dst) in c
            .templates
            .iter()
            .zip(union.slot_dests(&mut z_with, &mut a_with, &mut b_with, true, true))
        {
            stripes.push(t.fill(&c.trace, &expanded, nu, dst));
        }

        let mut z_no = vec![poison; union.packed_len()];
        let mut a_no = z_no.clone();
        let mut b_no = z_no.clone();
        for (t, dst) in c
            .templates
            .iter()
            .zip(union.slot_dests(&mut z_no, &mut a_no, &mut b_no, true, true))
        {
            t.fill_without_stripe(&c.trace, &expanded, nu, dst);
        }
        assert_eq!(z_no, z_with, "z buffer must be bit-identical without stripe");
        assert_eq!(a_no, a_with, "a buffer must be bit-identical without stripe");
        assert_eq!(b_no, b_with, "b buffer must be bit-identical without stripe");

        let q = union.compact_witness_unchecked(&z_no);
        let circuits: Vec<&dyn LincheckCircuit> = c
            .templates
            .iter()
            .map(|t| t.table.r1cs.csc_lincheck_circuit() as &dyn LincheckCircuit)
            .collect();
        let lc_slots: Vec<UnionLincheckSlot<'_>> = stripes
            .iter()
            .zip(&circuits)
            .map(|(s, &circuit)| UnionLincheckSlot {
                z_lincheck: s,
                circuit,
            })
            .collect();

        let mut ch_pt = FsChallenger::new(b"witgen-opt-direct-q-point");
        let col_vars = union.m_bool() - nu;
        let x_ab = QuirkyPoint {
            z_skip: SkipPoint::Phi8(ch_pt.sample_f128()),
            x_inner_rest: (0..col_vars - K_SKIP).map(|_| ch_pt.sample_f128()).collect(),
            x_outer: (0..nu).map(|_| ch_pt.sample_f128()).collect(),
        };
        let z_vec_stripe = union_bitbank_fold(&union, &lc_slots, &x_ab.x_outer);
        let z_vec_q = UnionLincheckSlot::bitbank_fold_from_dense_q(&union, &q, &x_ab.x_outer);
        let z_vec_z = UnionLincheckSlot::bitbank_fold_from_padded_z(&union, &z_no, &x_ab.x_outer);
        assert_eq!(z_vec_q, z_vec_stripe, "dense q bitbank fold must match stripe bit-for-bit");
        assert_eq!(z_vec_z, z_vec_stripe, "padded z bitbank fold must match stripe bit-for-bit");

        let mut ch1 = FsChallenger::new(DOMAIN);
        let (p1, cl1, g1) = prove_union_capture_z_vec_with_grinding(
            &union,
            &lc_slots,
            &x_ab,
            LincheckGrinding::per_challenge_128(),
            &mut ch1,
        );
        let mut ch2 = FsChallenger::new(DOMAIN);
        let (p2, cl2, g2) = UnionLincheckSlot::prove_union_from_dense_q_with_grinding(
            &union,
            &circuits,
            &q,
            &x_ab,
            LincheckGrinding::per_challenge_128(),
            &mut ch2,
        );
        assert_eq!(p1, p2);
        assert_eq!(cl1, cl2);
        assert_eq!(g1, g2);
        assert_eq!(ch1.sample_f128(), ch2.sample_f128());
    }

    #[test]
    #[ignore = "dev-host timing benchmark for sparse table fill and populate_wire_witness"]
    fn witgen_opt_dev_timings() {
        use crate::extension::{Context, Element, Fp2, Fp6};
        use crate::SCALAR_MODULUS;
        use ark_bn254::{Fq, Fq2, Fq6, Fr};
        use ark_ff::PrimeField as _;

        // 1. Sparse Field(Base, Mul): 8,192 live rows in nu=16 (65,536 capacity).
        {
            let (count, nu) = (8_192usize, 16usize);
            let b = CircuitBuilder::new();
            let f = PrimeField::new(&b, BASE_MODULUS);
            let mut pairs = Vec::with_capacity(count);
            for _ in 0..count {
                let x = BigUint::new_witness(&b, 4);
                let y = BigUint::new_witness(&b, 4);
                f.mul(&b, &x, &y);
                pairs.push((x, y));
            }
            let trace = b.build();
            let mut w = trace.new_witness_filler();
            let mut seed = 0x1234_5678_9abc_def0u64;
            let mut next_fq = || {
                let words: [u64; 4] = std::array::from_fn(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                });
                Fq::from_le_bytes_mod_order(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
                    .into_bigint()
                    .0
            };
            for (x, y) in &pairs {
                x.populate_limbs(&mut w, &next_fq());
                y.populate_limbs(&mut w, &next_fq());
            }
            trace.populate_wire_witness(&mut w);
            let t = Template::new(OpKind::Field(FieldModulus::Base, Kind::Mul), (0..count).collect(), 1 << nu);
            let k = t.table.r1cs.k();
            let mut z = vec![F128::new(u64::MAX, u64::MAX); (k / 128) << nu];
            let mut a = z.clone();
            let mut b_buf = z.clone();
            let mut samples = Vec::new();
            for _ in 0..6 {
                let start = Instant::now();
                let stripe = t.fill(&trace, &w, nu, SlotWitnessDest {
                    z: &mut z, a: &mut a, b: &mut b_buf,
                    elide_padding_writes: true, dead_padding_unread: true,
                });
                samples.push(start.elapsed().as_secs_f64() * 1e3);
                flock_core::scratch::give_u8(stripe);
            }
            samples.remove(0);
            samples.sort_by(|x, y| x.total_cmp(y));
            let mut no_stripe = Vec::new();
            for _ in 0..6 {
                let start = Instant::now();
                t.fill_without_stripe(&trace, &w, nu, SlotWitnessDest {
                    z: &mut z, a: &mut a, b: &mut b_buf,
                    elide_padding_writes: true, dead_padding_unread: true,
                });
                no_stripe.push(start.elapsed().as_secs_f64() * 1e3);
            }
            no_stripe.remove(0);
            no_stripe.sort_by(|x, y| x.total_cmp(y));
            println!("BENCH_BASE_MUL_SPARSE rows={count} cap={} threads={} median_ms={:.2} no_stripe_ms={:.2} samples={samples:.2?}",
                1 << nu, rayon::current_num_threads(), samples[samples.len() / 2], no_stripe[no_stripe.len() / 2]);
        }

        // 2. Sparse Field(Scalar, Mul): 4,096 live rows in nu=16 (65,536 capacity).
        {
            let (count, nu) = (4_096usize, 16usize);
            let b = CircuitBuilder::new();
            let f = PrimeField::new(&b, SCALAR_MODULUS);
            let mut pairs = Vec::with_capacity(count);
            for _ in 0..count {
                let x = BigUint::new_witness(&b, 4);
                let y = BigUint::new_witness(&b, 4);
                f.mul(&b, &x, &y);
                pairs.push((x, y));
            }
            let trace = b.build();
            let mut w = trace.new_witness_filler();
            let mut seed = 0xfedc_ba98_7654_3210u64;
            let mut next_fr = || {
                let words: [u64; 4] = std::array::from_fn(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                });
                Fr::from_le_bytes_mod_order(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
                    .into_bigint()
                    .0
            };
            for (x, y) in &pairs {
                x.populate_limbs(&mut w, &next_fr());
                y.populate_limbs(&mut w, &next_fr());
            }
            trace.populate_wire_witness(&mut w);
            let t = Template::new(OpKind::Field(FieldModulus::Scalar, Kind::Mul), (0..count).collect(), 1 << nu);
            let k = t.table.r1cs.k();
            let mut z = vec![F128::new(u64::MAX, u64::MAX); (k / 128) << nu];
            let mut a = z.clone();
            let mut b_buf = z.clone();
            let mut samples = Vec::new();
            for _ in 0..6 {
                let start = Instant::now();
                let stripe = t.fill(&trace, &w, nu, SlotWitnessDest {
                    z: &mut z, a: &mut a, b: &mut b_buf,
                    elide_padding_writes: true, dead_padding_unread: true,
                });
                samples.push(start.elapsed().as_secs_f64() * 1e3);
                flock_core::scratch::give_u8(stripe);
            }
            samples.remove(0);
            samples.sort_by(|x, y| x.total_cmp(y));
            println!("BENCH_SCALAR_MUL_SPARSE rows={count} cap={} threads={} median_ms={:.2} samples={samples:.2?}",
                1 << nu, rayon::current_num_threads(), samples[samples.len() / 2]);
        }

        // 3. Sparse Fp2Nonresidue: 4,096 live rows in nu=16 (65,536 capacity).
        {
            let (count, nu) = (4_096usize, 16usize);
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let inputs = (0..count).map(|_| {
                let x = Fp2::input(&ctx);
                let _ = x.nonresidue(&ctx);
                x
            }).collect::<Vec<_>>();
            let trace = b.build();
            let mut w = trace.new_witness_filler();
            for (i, x) in inputs.iter().enumerate() {
                x.populate(&mut w, Fq2::new(Fq::from(i as u64 + 1), Fq::from(i as u64 * 7 + 3)));
            }
            trace.populate_wire_witness(&mut w);
            let ids = trace.ops.iter().enumerate()
                .filter_map(|(i, o)| (o.kind == OpKind::Fp2Nonresidue).then_some(i))
                .collect::<Vec<_>>();
            let t = Template::new(OpKind::Fp2Nonresidue, ids, 1 << nu);
            let k = t.table.r1cs.k();
            let mut z = vec![F128::new(u64::MAX, u64::MAX); (k / 128) << nu];
            let mut a = z.clone();
            let mut b_buf = z.clone();
            let mut samples = Vec::new();
            for _ in 0..6 {
                let start = Instant::now();
                let stripe = t.fill(&trace, &w, nu, SlotWitnessDest {
                    z: &mut z, a: &mut a, b: &mut b_buf,
                    elide_padding_writes: true, dead_padding_unread: true,
                });
                samples.push(start.elapsed().as_secs_f64() * 1e3);
                flock_core::scratch::give_u8(stripe);
            }
            samples.remove(0);
            samples.sort_by(|x, y| x.total_cmp(y));
            println!("BENCH_FP2_NONRESIDUE_SPARSE rows={count} cap={} threads={} median_ms={:.2} samples={samples:.2?}",
                1 << nu, rayon::current_num_threads(), samples[samples.len() / 2]);
        }

        // 4. populate_wire_witness mixed trace (~1M ops: 77% Word(Select), plus field/fp2/linear ops).
        {
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let fq_field = PrimeField::new(&b, BASE_MODULUS);
            let fr_field = PrimeField::new(&b, SCALAR_MODULUS);
            let mut cur_w = b.add_constant_64(0x1234_5678_9abc_def0);
            let sel_cond = BigUint::new_witness(&b, 1).limbs[0];
            let sel_alt = BigUint::new_witness(&b, 1).limbs[0];
            for _ in 0..770_000 {
                cur_w = b.select(sel_cond, cur_w, sel_alt);
            }
            for _ in 0..50_000 {
                cur_w = b.bxor(cur_w, sel_alt);
            }
            let a_fq_init = BigUint::new_witness(&b, 4);
            let mut a_fq = a_fq_init.clone();
            let b_fq = BigUint::new_witness(&b, 4);
            for _ in 0..50_000 {
                a_fq = fq_field.mul(&b, &a_fq, &b_fq);
            }
            for _ in 0..20_000 {
                a_fq = fq_field.add(&b, &a_fq, &b_fq);
            }
            for _ in 0..20_000 {
                a_fq = fq_field.sub(&b, &a_fq, &b_fq);
            }
            let a_fr_init = BigUint::new_witness(&b, 4);
            let mut a_fr = a_fr_init.clone();
            let b_fr = BigUint::new_witness(&b, 4);
            for _ in 0..30_000 {
                a_fr = fr_field.mul(&b, &a_fr, &b_fr);
            }
            let fp2_a_init = Fp2::input(&ctx);
            let mut fp2_a = fp2_a_init.clone();
            let fp2_b = Fp2::input(&ctx);
            for _ in 0..30_000 {
                fp2_a = fp2_a.mul(&ctx, &fp2_b);
            }
            for _ in 0..10_000 {
                fp2_a = fp2_a.nonresidue(&ctx);
            }
            let fp6_a_init = Fp6::input(&ctx);
            let mut fp6_a = fp6_a_init.clone();
            let fp6_b = Fp6::input(&ctx);
            for _ in 0..2_000 {
                fp6_a = fp6_a.mul(&ctx, &fp6_b);
            }
            let trace = b.build();
            let mut init = trace.new_witness_filler();
            init[sel_cond] = 1u64 << 63;
            init[sel_alt] = 0xdead_beef_cafe_babe;
            a_fq_init.populate_limbs(&mut init, &Fq::from(7u64).into_bigint().0);
            b_fq.populate_limbs(&mut init, &Fq::from(13u64).into_bigint().0);
            a_fr_init.populate_limbs(&mut init, &Fr::from(11u64).into_bigint().0);
            b_fr.populate_limbs(&mut init, &Fr::from(17u64).into_bigint().0);
            fp2_a_init.populate(&mut init, Fq2::new(Fq::from(3u64), Fq::from(5u64)));
            fp2_b.populate(&mut init, Fq2::new(Fq::from(19u64), Fq::from(23u64)));
            fp6_a_init.populate(&mut init, Fq6::new(
                Fq2::new(Fq::from(2u64), Fq::from(3u64)),
                Fq2::new(Fq::from(5u64), Fq::from(7u64)),
                Fq2::new(Fq::from(11u64), Fq::from(13u64)),
            ));
            fp6_b.populate(&mut init, Fq6::new(
                Fq2::new(Fq::from(17u64), Fq::from(19u64)),
                Fq2::new(Fq::from(23u64), Fq::from(29u64)),
                Fq2::new(Fq::from(31u64), Fq::from(37u64)),
            ));
            let mut samples = Vec::new();
            let mut last_hash = String::new();
            for _ in 0..6 {
                let mut w = init.clone();
                let start = Instant::now();
                trace.populate_wire_witness(&mut w);
                samples.push(start.elapsed().as_secs_f64() * 1e3);
                let mut h = blake3::Hasher::new();
                for word in &w {
                    h.update(&word.to_le_bytes());
                }
                last_hash = h.finalize().to_hex().to_string();
            }
            samples.remove(0);
            samples.sort_by(|x, y| x.total_cmp(y));
            println!("BENCH_POPULATE ops={} median_ms={:.2} samples={samples:.2?} digest={last_hash}",
                trace.ops.len(), samples[samples.len() / 2]);
        }
    }

    #[test]
    fn select16_packed_matrix_oracle() {
        use crate::trace::BigUint;
        let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for (count, capacity) in [(1usize, 16usize), (255, 256), (256, 256), (257, 512), (257, 128)] {
            let builder = CircuitBuilder::new();
            let mut sels = Vec::with_capacity(count);
            let mut tables = Vec::with_capacity(count);
            for _ in 0..count {
                let s = BigUint::new_witness(&builder, 4);
                let entries: [BigUint; 16] = std::array::from_fn(|_| BigUint::new_witness(&builder, 4));
                let refs: [&BigUint; 16] = std::array::from_fn(|i| &entries[i]);
                builder.select16(s.limbs.clone().try_into().unwrap(), &refs);
                sels.push(s);
                tables.push(entries);
            }
            let trace = builder.build();
            let mut seed = 0xa076_1d64_78bd_642fu64 ^ (count as u64);
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let mut w = trace.new_witness_filler();
            for i in 0..count {
                let idx = i % 16;
                let s_vals: [u64; 4] = std::array::from_fn(|k| {
                    (next() & ((1u64 << 63) - 1)) | (((idx as u64 >> k) & 1) << 63)
                });
                sels[i].populate_limbs(&mut w, &s_vals);
                for entry in &tables[i] {
                    let limbs: [u64; 4] = std::array::from_fn(|_| next());
                    entry.populate_limbs(&mut w, &limbs);
                }
            }
            trace.populate_wire_witness(&mut w);
            let ids: Vec<usize> = trace
                .ops
                .iter()
                .enumerate()
                .filter_map(|(i, o)| (o.kind == OpKind::Select16).then_some(i))
                .collect();
            assert_eq!(ids.len(), count);
            let t = Template::new(OpKind::Select16, ids.clone(), capacity);
            let rows = ids.len().div_ceil(t.pack);
            for row in 0..rows {
                assert!(t.table.satisfies(&t.row(&trace, &w, row)));
            }
            let nu = capacity.ilog2() as usize;
            let compare = |w: &WitnessFiller, elide: bool, poison: usize| {
                compare_fill_mode(&t, &trace, w, nu, elide, elide, poison);
                single.install(|| compare_fill_mode(&t, &trace, w, nu, elide, elide, poison));
                assert_eq!(t.task_rows.lock().unwrap().as_slice(), [rows]);
            };
            compare(&w, false, 1);
            compare(&w, true, 2);
            // Forged output of the last operation reaches Z/A/B unrepaired and fails the row.
            let last = &trace.ops[*ids.last().unwrap()];
            for &wire in &[last.outputs[0], last.outputs[3]] {
                let mut bad = w.clone();
                bad[wire] ^= 1u64 << 63;
                compare(&bad, false, 2);
                assert!(!t.table.satisfies(&t.row(&trace, &bad, (ids.len() - 1) / t.pack)));
            }
            println!(
                "SELECT16_PACKED count={count} pack={} rows={rows} capacity={capacity} scalar_ZAB=true single_task_ZAB=true forged_output_ZAB=true",
                t.pack
            );
        }
    }

    #[test]
    fn select16_registered_proof_reload() {
        use crate::extension::{Context, Element, Fp2};
        use crate::trace::BigUint;
        use ark_bn254::{Fq, Fq2};
        // Chained 16-way Fp2 selects followed by an Fp2 product (giving registered m=22 Fast geometry).
        let build = |stages: usize| {
            let b = CircuitBuilder::new();
            let ctx = Context::new(&b);
            let mut stage_sels = Vec::with_capacity(stages);
            let mut stage_entries = Vec::with_capacity(stages);
            let mut outputs: Vec<Fp2> = Vec::with_capacity(stages);
            for s_idx in 0..stages {
                let sel = BigUint::new_inout(&b, 4);
                let mut entries: [Fp2; 16] = std::array::from_fn(|_| Fp2::witness(&ctx));
                if s_idx > 0 {
                    entries[11] = outputs[s_idx - 1].clone();
                }
                let out = Fp2::select16(&ctx, sel.limbs.clone().try_into().unwrap(), &entries);
                stage_sels.push(sel);
                stage_entries.push(entries);
                outputs.push(out);
            }
            let prod = outputs.last().unwrap().mul(&ctx, &Fp2::constant(&ctx, Fq2::new(Fq::from(3u64), Fq::from(5u64))));
            let expected = Fp2::input(&ctx);
            prod.assert_equal(&ctx, &expected);
            (CompiledTrace::new(b.build()), stage_sels, stage_entries, outputs, prod, expected)
        };
        let (c, sels, entries, outputs, prod, expected) = build(2);
        let ts = c.templates.iter().position(|t| t.kind == OpKind::Select16).unwrap();
        assert_eq!(c.counts[ts], 4);
        let factor = Fq2::new(Fq::from(3u64), Fq::from(5u64));
        let entry_val = |stage: usize, m: usize, salt: u64| {
            let base = salt * 1000 + (stage as u64) * 100 + (m as u64) + 1;
            Fq2::new(Fq::from(base), Fq::from(base * 7 + 3))
        };
        let fill_case = |idx0: usize, idx1: usize, salt: u64| {
            c.populate_witness(|w| {
                for (stage, idx) in [(0usize, idx0), (1usize, idx1)] {
                    let sv: [u64; 4] = std::array::from_fn(|k| {
                        (salt.wrapping_add((stage * 17 + k) as u64)) & ((1u64 << 63) - 1)
                            | (((idx as u64 >> k) & 1) << 63)
                    });
                    sels[stage].populate_limbs(w, &sv);
                    for (m, e) in entries[stage].iter().enumerate() {
                        if stage == 1 && m == 11 {
                            continue;
                        }
                        e.populate(w, entry_val(stage, m, salt));
                    }
                }
                let final_sel = if idx1 == 11 {
                    entry_val(0, idx0, salt)
                } else {
                    entry_val(1, idx1, salt)
                };
                expected.populate(w, final_sel * factor);
            })
        };
        let w = fill_case(6, 11, 1);
        assert!(c.check(&w));
        let public: Vec<u64> = c.trace.public.iter().map(|&i| w[i]).collect();
        let expanded = c.expanded_witness(&w);
        let mut rows: Vec<Vec<Vec<bool>>> = c
            .templates
            .iter()
            .map(|t| {
                (0..t.operations.len().div_ceil(t.pack))
                    .map(|r| t.row(&c.trace, &expanded, r))
                    .collect()
            })
            .collect();
        assert!(wiring_ok(&c, &rows, &public));
        // Copy binding: locally valid Select16 row from another witness fails wiring.
        let other = fill_case(3, 11, 2);
        let orig = rows[ts][0].clone();
        rows[ts][0] = c.templates[ts].row(&c.trace, &c.expanded_witness(&other), 0);
        assert!(c.templates[ts].table.satisfies(&rows[ts][0]));
        assert!(!wiring_ok(&c, &rows, &public));
        rows[ts][0] = orig;
        assert!(wiring_ok(&c, &rows, &public));
        // Forged stage-1 output retained while stage-2 descendant and Fp2Mul are rehinted.
        let stage0_c0 = &outputs[0].c0.0.limbs;
        let producer = c
            .trace
            .ops
            .iter()
            .position(|o| o.outputs == *stage0_c0)
            .unwrap();
        assert_eq!(c.trace.ops[producer].kind, OpKind::Select16);
        let mut bad = w.clone();
        bad[stage0_c0[0]] ^= 1;
        let retained = bad[stage0_c0[0]];
        let suffix = Trace {
            values: vec![],
            public: vec![],
            ops: c.trace.ops[producer + 1..].to_vec(),
        };
        suffix.populate_wire_witness(&mut bad);
        assert_eq!(bad[stage0_c0[0]], retained, "forged stage-1 output must stay retained");
        for (&ew, &pw) in expected.wires().iter().zip(&prod.wires()) {
            bad[ew] = bad[pw];
        }
        assert!(!c.check(&bad));
        let bad_exp = c.expanded_witness(&bad);
        assert!(!c.templates[ts].table.satisfies(&c.templates[ts].row(&c.trace, &bad_exp, 0)));
        for r in 1..c.counts[ts] {
            assert!(c.templates[ts].table.satisfies(&c.templates[ts].row(&c.trace, &bad_exp, r)));
        }
        // Registered proof save, reload on rebuilt root, public/proof/shape mutations.
        let proof = c.prove(&w);
        assert!(c.verify(&proof, &public));
        let artifacts = SplitArtifacts::new("select16");
        std::fs::write(artifacts.path.join("select16-proof.bin"), &proof).unwrap();
        std::fs::write(artifacts.path.join("select16-root.bin"), c.circuit.digest()).unwrap();
        drop(c);
        let (c, _, _, _, _, _) = build(2);
        let root = std::fs::read(artifacts.path.join("select16-root.bin")).unwrap();
        assert_eq!(root.as_slice(), c.circuit.digest().as_slice());
        let saved = std::fs::read(artifacts.path.join("select16-proof.bin")).unwrap();
        assert!(c.verify(&saved, &public));
        for i in 0..public.len() {
            let mut bad_pub = public.clone();
            bad_pub[i] ^= 1u64 << 63;
            assert!(!c.verify(&saved, &bad_pub), "selector/output mutation {i}");
        }
        let mut corrupt = saved.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 1;
        assert!(!c.verify(&corrupt, &public));
        let (wrong, _, _, _, _, _) = build(3);
        assert_ne!(wrong.circuit.digest(), c.circuit.digest());
        assert!(!wrong.verify(&saved, &public));
        println!(
            "SELECT16_REGISTERED proof_bytes={} public_mutations={} m={} forged_retained=true root_rebuild=true shape_reject=true",
            saved.len(),
            public.len(),
            c.params.m
        );
    }

}
