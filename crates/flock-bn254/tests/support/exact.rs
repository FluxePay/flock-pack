use flock_bn254::{
    backend::{CompiledTrace, Geometry},
    tables::{ArithmeticTable, Kind},
    trace::{FieldModulus, OpKind, Trace},
};
use num_bigint::BigUint;

pub fn preflight(label: &str, g: &Geometry) {
    let variable = 24 * (g.padded_bits as u64 / 8)
        + 512 * g.committed_words as u64
        + 1024 * g.copy_cells as u64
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
    let report = serde_json::json!({"primitive":label,"variable_upper":variable,"required":required,
        "available":available,"dense_words":g.dense_words,"committed_words":g.committed_words,
        "copy_cells":g.copy_cells,"padded_bits":g.padded_bits,"allowed":available>=required});
    println!("EXACT_PREFLIGHT {report}");
    if let Some(dir) = std::env::var_os("SNARKPACK_PRIMITIVE_ARTIFACT_DIR") {
        std::fs::write(
            std::path::PathBuf::from(dir).join(format!("{label}-preflight.json")),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }
    assert!(available >= required, "primitive resource reserve");
}

pub struct CopyAttack {
    cells: Vec<usize>,
    changed: usize,
    widths: Vec<(usize, usize)>,
}
impl CopyAttack {
    pub fn check(&self, c: &CompiledTrace) {
        assert_eq!(
            self.widths,
            c.registry
                .types()
                .iter()
                .map(|t| (1 << t.k_log, t.io_schema.len()))
                .collect::<Vec<_>>()
        );
        let class = c
            .circuit
            .wires()
            .iter()
            .find(|class| class.contains(&self.changed))
            .unwrap();
        assert!(
            class.iter().any(|cell| !self.cells.contains(cell)),
            "locally valid rehint must break registered copy edge"
        );
        println!(
            "EXACT_REHINT_COPY changed_cell={} class_size={}",
            self.changed,
            class.len()
        );
    }
}

// Reconstruct only cell addresses from the public operation/geometry inventory;
// compare them against the real registered circuit's copy classes.
pub fn copy_attack(t: &Trace, g: &Geometry, w: &[u64], changed: &[u64]) -> CopyAttack {
    let normalize = |k| {
        if k == OpKind::InverseFq {
            OpKind::Field(FieldModulus::Base, Kind::Mul)
        } else {
            k
        }
    };
    let mut groups: Vec<(OpKind, Vec<usize>)> = Vec::new();
    for (i, op) in t.ops.iter().enumerate() {
        let k = normalize(op.kind);
        if let Some(group) = groups.iter_mut().find(|v| v.0 == k) {
            group.1.push(i);
        } else {
            groups.push((k, vec![i]));
        }
    }
    let shape = |k| g.tables.iter().find(|x| x.kind == k).unwrap();
    groups.sort_by_key(|(k, _)| std::cmp::Reverse(shape(*k).width));
    let widths = groups
        .iter()
        .map(|(k, _)| {
            let s = shape(*k);
            (s.width, s.pack * s.ports)
        })
        .collect();
    let integer = |ids: &[usize], values: &[u64]| {
        BigUint::from_bytes_le(
            &ids.iter()
                .flat_map(|&i| values[i].to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let table = ArithmeticTable::new(Kind::Mul, flock_bn254::BASE_MODULUS);
    let mut slot = 0;
    for (kind, ids) in groups {
        let s = shape(kind);
        if kind == OpKind::Field(FieldModulus::Base, Kind::Mul) {
            for (j, i) in ids.into_iter().enumerate() {
                let op = &t.ops[i];
                if op.kind == OpKind::InverseFq {
                    continue;
                }
                let a = integer(&op.inputs[..4], w);
                let b = integer(&op.inputs[4..], w);
                let aa = integer(&op.inputs[..4], changed);
                let bb = integer(&op.inputs[4..], changed);
                if a == aa && b == bb {
                    continue;
                }
                let original = table.witness(&a, &b);
                let fresh = table.witness(&aa, &bb);
                assert!(table.satisfies(&original) && table.satisfies(&fresh));
                let mut stale = original.clone();
                stale[..512].copy_from_slice(&fresh[..512]);
                if table.satisfies(&stale) {
                    continue;
                }
                assert!(
                    !table.satisfies(&stale),
                    "raw input mutation with stale local hints"
                );
                let cells = (0..12)
                    .map(|p| (slot + (j % s.pack) * s.ports + p) * g.capacity + j / s.pack)
                    .collect::<Vec<_>>();
                let p = op.inputs.iter().position(|&v| w[v] != changed[v]).unwrap();
                return CopyAttack {
                    changed: cells[p],
                    cells,
                    widths,
                };
            }
        }
        slot += s.pack * s.ports;
    }
    panic!("no raw arithmetic row attack found");
}

pub fn verify_attacks(c: &CompiledTrace, proof: &[u8], public: &[u64]) {
    assert!(c.verify(proof, public));
    for i in 0..public.len() {
        let mut bad = public.to_vec();
        bad[i] ^= 1;
        assert!(!c.verify(proof, &bad));
    }
    assert!(!c.verify(proof, &public[..public.len() - 1]));
    assert!(!c.verify(proof, &[public, &[0]].concat()));
    let mut bad = proof.to_vec();
    let mid = bad.len() / 2;
    bad[mid] ^= 1;
    assert!(!c.verify(&bad, public));
}
pub fn save(label: &str, proof: &[u8], public: &[u64]) {
    if let Some(dir) = std::env::var_os("SNARKPACK_PRIMITIVE_ARTIFACT_DIR") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::write(dir.join(format!("{label}-proof.bin")), proof).unwrap();
        std::fs::write(
            dir.join(format!("{label}-public.json")),
            serde_json::to_vec(public).unwrap(),
        )
        .unwrap();
    }
}
