//! Fixed operation trace. Native evaluation supplies advice; bounded tables check it.
use crate::{
    BASE_MODULUS, SCALAR_MODULUS,
    tables::{
        ArithmeticTable, BooleanBuilder, BooleanTable, Combination, Expr, Fp2FrobeniusTable,
        FpMulConstTable, FrobFp2Id, FrobFpId, Gate, Kind, LinearTable, fq_mul_std, fr_mul_std,
        reduce_limbs,
    },
};
use ark_bn254::{Fq, Fr};
use ark_ff::{BigInt, Field, PrimeField as _};
use num_bigint::BigUint as Integer;
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
};
pub type Wire = usize;
pub type WitnessFiller = Vec<u64>;
#[derive(Clone)]
pub struct BigUint {
    pub limbs: Vec<Wire>,
}
pub const SCALAR_SPLIT_D: u128 = 147946756881789318990833708069417712966;

impl BigUint {
    /// Exact Euclidean split; both outputs retain four limbs and have zero high halves.
    pub fn scalar_split(&self, b: &CircuitBuilder) -> (Self, Self) {
        assert_eq!(self.limbs.len(), 4);
        let out = b.emit(OpKind::Word(WordKind::ScalarSplit), self.limbs.clone(), 8);
        (Self { limbs: out[..4].to_vec() }, Self { limbs: out[4..].to_vec() })
    }
    pub fn new_inout(b: &CircuitBuilder, n: usize) -> Self {
        Self {
            limbs: (0..n).map(|_| b.input(true)).collect(),
        }
    }
    pub fn new_witness(b: &CircuitBuilder, n: usize) -> Self {
        Self {
            limbs: (0..n).map(|_| b.input(false)).collect(),
        }
    }
    pub fn populate_limbs(&self, w: &mut WitnessFiller, x: &[u64]) {
        assert_eq!(x.len(), self.limbs.len());
        for (&i, &v) in self.limbs.iter().zip(x) {
            w[i] = v;
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WordKind {
    And,
    Or,
    Xor,
    Not,
    Eq,
    Shl,
    Select,
    AssertEq,
    AssertEqCond,
    RangeQ,
    RangeR,
    /// Four canonical Fr input limbs; quotient four then remainder four output limbs.
    ScalarSplit,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldModulus {
    Base,
    Scalar,
}
impl FieldModulus {
    pub fn limbs(self) -> [u64; 4] {
        match self {
            Self::Base => BASE_MODULUS,
            Self::Scalar => SCALAR_MODULUS,
        }
    }
    fn from_limbs(limbs: [u64; 4]) -> Self {
        match limbs {
            BASE_MODULUS => Self::Base,
            SCALAR_MODULUS => Self::Scalar,
            _ => panic!("unsupported field modulus"),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpKind {
    Field(FieldModulus, Kind),
    /// Fq-only: four canonical components in, two canonical components out.
    Fp2Mul,
    /// Fq-only (a+bu)(9+u): two canonical components in, two canonical components out.
    Fp2Nonresidue,
    /// Fq-only constant multiplication by a fixed BN254 Frobenius Fp root: four limbs in, four out.
    FpMulConst(FrobFpId),
    /// Fq-only constant multiplication by a fixed BN254 Frobenius Fp2 root: eight limbs in, eight out.
    Fp2Frobenius(FrobFp2Id),
    /// Fq-only Toom-3 values of an Fp6 element at 1, -1 and u: six canonical components in and out.
    Fp6Evaluate,
    /// Fq-only Fp6 product from the Fp2 products at 0, 1, -1, u and ∞: ten canonical
    /// components in, six canonical components out.
    Fp6Interpolate,
    /// Fq-only Granger–Scott pair sums a + b, a + ξb: four canonical components in and out.
    CyclotomicSums,
    /// Fq-only Granger–Scott pair outputs 3(w - t - ξt) - 2x and 6t + 2y from
    /// w, t, x, y: eight canonical components in, four out.
    CyclotomicOutputs,
    /// As `CyclotomicOutputs` with the second output 6ξt + 2y.
    CyclotomicOutputsXi,
    /// 16-way four-limb word select: four selector words and sixteen four-limb entries in, four limbs out.
    Select16,
    InverseFq,
    Blake3,
    Bridge,
    WeightedMac,
    Word(WordKind),
}
impl OpKind {
    /// Input element count and outputs of an exact linear-relation kind.
    pub(crate) fn linear(self) -> Option<(usize, &'static [Combination])> {
        match self {
            Self::Fp6Evaluate => Some((6, &crate::tables::FP6_EVALUATION)),
            Self::Fp6Interpolate => Some((10, &crate::tables::FP6_INTERPOLATION)),
            Self::CyclotomicSums => Some((4, &crate::tables::CYCLOTOMIC_SUMS)),
            Self::CyclotomicOutputs => Some((8, &crate::tables::CYCLOTOMIC_OUTPUTS)),
            Self::CyclotomicOutputsXi => Some((8, &crate::tables::CYCLOTOMIC_OUTPUTS_XI)),
            _ => None,
        }
    }
}
#[derive(Clone, Debug)]
pub struct Operation {
    pub kind: OpKind,
    pub inputs: Vec<Wire>,
    pub outputs: Vec<Wire>,
}
const _: () = assert!(std::mem::size_of::<Operation>() <= 96);
/// Exact wire identity is required: equal advice values do not identify inputs.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct OperationKey<const N: usize> {
    kind: OpKind,
    inputs: [Wire; N],
    input_arity: usize,
    output_arity: usize,
}
impl<const N: usize> OperationKey<N> {
    /// The first `2 * swap` inputs are the two operands of a symmetric relation.
    fn new(kind: OpKind, inputs: &[Wire], output_arity: usize, swap: usize) -> Self {
        assert!(inputs.len() <= N && 2 * swap <= inputs.len());
        let mut key = Self {
            kind,
            inputs: [0; N],
            input_arity: inputs.len(),
            output_arity,
        };
        key.inputs[..inputs.len()].copy_from_slice(inputs);
        // Compare complete operands; limb order within each field element is semantic.
        if swap != 0 {
            let (a, b) = key.inputs[..2 * swap].split_at_mut(swap);
            if a > b {
                a.swap_with_slice(b);
            }
        }
        key
    }
}
/// Interned operations: outputs are determined by the inputs, or there are none.
enum Interned {
    Narrow(OperationKey<8>),
    /// Fp2 products have four input field elements.
    Fp2(OperationKey<16>),
    /// Fp6 linear relations have up to ten input field elements.
    Wide(OperationKey<40>),
    /// 16-way four-limb word select: four selector words and sixteen four-limb entries.
    Select16(OperationKey<68>),
}
impl Interned {
    fn new(kind: OpKind, inputs: &[Wire], output_arity: usize) -> Option<Self> {
        let swap = match kind {
            OpKind::Field(_, Kind::Add | Kind::Mul) if output_arity == 4 => 4,
            OpKind::Field(_, Kind::Sub) | OpKind::InverseFq if output_arity == 4 => 0,
            // (a+bu)(c+du) has the same integer products A, B, C in either operand order.
            OpKind::Fp2Mul if output_arity == 8 => {
                return Some(Self::Fp2(OperationKey::new(kind, inputs, output_arity, 8)));
            }
            OpKind::Fp2Nonresidue | OpKind::Fp2Frobenius(_) if output_arity == 8 => 0,
            OpKind::FpMulConst(_) if output_arity == 4 => 0,
            k if k.linear().is_some_and(|(_, outputs)| output_arity == 4 * outputs.len()) => {
                return Some(Self::Wide(OperationKey::new(kind, inputs, output_arity, 0)));
            }
            OpKind::Select16 if output_arity == 4 => {
                return Some(Self::Select16(OperationKey::new(kind, inputs, output_arity, 0)));
            }
            OpKind::Word(WordKind::And | WordKind::Or | WordKind::Xor | WordKind::Eq)
                if output_arity == 1 =>
            {
                1
            }
            OpKind::Word(WordKind::Not | WordKind::Shl | WordKind::Select) if output_arity == 1 => {
                0
            }
            OpKind::Word(WordKind::AssertEq | WordKind::AssertEqCond) if output_arity == 0 => 1,
            OpKind::Word(WordKind::ScalarSplit) if output_arity == 8 => 0,
            _ => return None,
        };
        Some(Self::Narrow(OperationKey::new(
            kind,
            inputs,
            output_arity,
            swap,
        )))
    }
}
#[derive(Default)]
struct State {
    values: Vec<Option<u64>>,
    public: Vec<Wire>,
    ops: Vec<Operation>,
    canonical: HashSet<([Wire; 4], [u64; 4])>,
    constants: HashMap<u64, Wire>,
    derived: HashMap<OperationKey<8>, usize>,
    derived_fp2: HashMap<OperationKey<16>, usize>,
    derived_wide: HashMap<OperationKey<40>, usize>,
    derived_select16: HashMap<OperationKey<68>, usize>,
}
#[derive(Default)]
pub struct CircuitBuilder {
    state: RefCell<State>,
}
impl CircuitBuilder {
    pub fn new() -> Self {
        Self::default()
    }
    fn input(&self, public: bool) -> Wire {
        let mut s = self.state.borrow_mut();
        let i = s.values.len();
        s.values.push(None);
        if public {
            s.public.push(i);
        }
        i
    }
    pub fn add_constant_64(&self, v: u64) -> Wire {
        let mut s = self.state.borrow_mut();
        if let Some(&i) = s.constants.get(&v) {
            return i;
        }
        let i = s.values.len();
        s.values.push(Some(v));
        s.constants.insert(v, i);
        i
    }
    pub fn add_constant(&self, v: u64) -> Wire {
        self.add_constant_64(v)
    }
    fn emit(&self, kind: OpKind, inputs: Vec<Wire>, n: usize) -> Vec<Wire> {
        let mut s = self.state.borrow_mut();
        let key = Interned::new(kind, &inputs, n);
        let shared = match &key {
            Some(Interned::Narrow(key)) => s.derived.get(key),
            Some(Interned::Fp2(key)) => s.derived_fp2.get(key),
            Some(Interned::Wide(key)) => s.derived_wide.get(key),
            Some(Interned::Select16(key)) => s.derived_select16.get(key),
            None => None,
        };
        if let Some(index) = shared.copied() {
            return s.ops[index].outputs.clone();
        }
        let outputs = (0..n)
            .map(|_| {
                let i = s.values.len();
                s.values.push(None);
                i
            })
            .collect::<Vec<_>>();
        if let Some(key) = key {
            let index = s.ops.len();
            match key {
                Interned::Narrow(key) => s.derived.insert(key, index),
                Interned::Fp2(key) => s.derived_fp2.insert(key, index),
                Interned::Wide(key) => s.derived_wide.insert(key, index),
                Interned::Select16(key) => s.derived_select16.insert(key, index),
            };
        }
        s.ops.push(Operation {
            kind,
            inputs,
            outputs: outputs.clone(),
        });
        outputs
    }
    fn word(&self, kind: WordKind, inputs: &[Wire]) -> Wire {
        let constants = inputs
            .iter()
            .map(|&i| self.state.borrow().values[i])
            .collect::<Option<Vec<_>>>();
        if let Some(v) = constants {
            return self.add_constant_64(word_eval(kind, &v));
        }
        self.emit(OpKind::Word(kind), inputs.to_vec(), 1)[0]
    }
    pub fn band(&self, a: Wire, b: Wire) -> Wire {
        if a == b {
            a
        } else {
            self.word(WordKind::And, &[a, b])
        }
    }
    pub fn bor(&self, a: Wire, b: Wire) -> Wire {
        if a == b {
            a
        } else {
            self.word(WordKind::Or, &[a, b])
        }
    }
    pub fn bxor(&self, a: Wire, b: Wire) -> Wire {
        if a == b {
            self.add_constant_64(0)
        } else {
            self.word(WordKind::Xor, &[a, b])
        }
    }
    pub fn bnot(&self, a: Wire) -> Wire {
        self.word(WordKind::Not, &[a])
    }
    pub fn icmp_eq(&self, a: Wire, b: Wire) -> Wire {
        if a == b {
            self.add_constant_64(u64::MAX)
        } else {
            self.word(WordKind::Eq, &[a, b])
        }
    }
    pub fn shl(&self, a: Wire, n: u32) -> Wire {
        // The constrained Shl table admits amounts 0..=63 only; constants obey the same bound.
        assert!(n < 64, "shift amount above 63");
        let amount = self.add_constant_64(n as u64);
        self.word(WordKind::Shl, &[a, amount])
    }
    pub fn select(&self, c: Wire, a: Wire, b: Wire) -> Wire {
        if a == b {
            a
        } else {
            self.word(WordKind::Select, &[c, a, b])
        }
    }
    /// Exact 16-way select over four-limb values using bit 63 of four selector words.
    pub fn select16(&self, selectors: [Wire; 4], entries: &[&BigUint; 16]) -> BigUint {
        for e in entries {
            assert_eq!(e.limbs.len(), 4);
        }
        if entries[1..].iter().all(|e| e.limbs == entries[0].limbs) {
            return entries[0].clone();
        }
        let sel_consts = {
            let s = self.state.borrow();
            selectors.iter().map(|&w| s.values[w]).collect::<Option<Vec<_>>>()
        };
        if let Some(v) = sel_consts {
            let index = (0..4).fold(0usize, |acc, k| acc | (((v[k] >> 63) as usize) << k));
            return entries[index].clone();
        }
        let mut inputs = Vec::with_capacity(68);
        inputs.extend_from_slice(&selectors);
        for e in entries {
            inputs.extend_from_slice(&e.limbs);
        }
        BigUint {
            limbs: self.emit(OpKind::Select16, inputs, 4),
        }
    }
    pub fn assert_eq(&self, _: &str, a: Wire, b: Wire) {
        if a != b {
            self.emit(OpKind::Word(WordKind::AssertEq), vec![a, b], 0);
        }
    }
    pub fn assert_eq_cond(&self, _: &str, a: Wire, b: Wire, c: Wire) {
        if a != b {
            self.emit(OpKind::Word(WordKind::AssertEqCond), vec![a, b, c], 0);
        }
    }
    pub(crate) fn weighted_mac(&self, rho: &BigUint, x: &BigUint, t: &BigUint) -> BigUint {
        assert_eq!(rho.limbs.len(), 4);
        assert_eq!(x.limbs.len(), 4);
        assert_eq!(t.limbs.len(), 4);
        let inputs = rho
            .limbs
            .iter()
            .chain(&x.limbs)
            .chain(&t.limbs)
            .copied()
            .collect();
        let limbs = self.emit(OpKind::WeightedMac, inputs, 4);
        self.state
            .borrow_mut()
            .canonical
            .insert((limbs.clone().try_into().unwrap(), SCALAR_MODULUS));
        BigUint { limbs }
    }
    pub(crate) fn compress(&self, inputs: Vec<Wire>) -> Vec<Wire> {
        assert_eq!(inputs.len(), 14);
        self.emit(OpKind::Blake3, inputs, 8)
    }
    pub(crate) fn fp2_mul(&self, values: [&BigUint; 4]) -> (BigUint, BigUint) {
        for v in values { assert_eq!(v.limbs.len(), 4); }
        let inputs = values.iter().flat_map(|v| v.limbs.iter().copied()).collect::<Vec<_>>();
        let constants = inputs.iter().map(|&i| self.state.borrow().values[i]).collect::<Option<Vec<_>>>();
        let output = if let Some(v) = constants.filter(|v| v.chunks_exact(4)
            .all(|x| integer(x) < integer(&BASE_MODULUS))) {
            crate::tables::Fp2MulTable::evaluate(&v).into_iter().map(|x| self.add_constant_64(x)).collect()
        } else {
            self.emit(OpKind::Fp2Mul, inputs, 8)
        };
        for part in output.chunks_exact(4) {
            self.state.borrow_mut().canonical.insert((part.try_into().unwrap(), BASE_MODULUS));
        }
        (BigUint { limbs: output[..4].to_vec() }, BigUint { limbs: output[4..].to_vec() })
    }
    pub(crate) fn fp2_nonresidue(&self, values: [&BigUint; 2]) -> (BigUint, BigUint) {
        for v in values { assert_eq!(v.limbs.len(), 4); }
        let inputs = values.iter().flat_map(|v| v.limbs.iter().copied()).collect::<Vec<_>>();
        let constants = inputs.iter().map(|&i| self.state.borrow().values[i]).collect::<Option<Vec<_>>>();
        let output = if let Some(v) = constants.filter(|v| v.chunks_exact(4)
            .all(|x| integer(x) < integer(&BASE_MODULUS))) {
            crate::tables::Fp2NonresidueTable::evaluate(&v).into_iter().map(|x| self.add_constant_64(x)).collect()
        } else {
            self.emit(OpKind::Fp2Nonresidue, inputs, 8)
        };
        for part in output.chunks_exact(4) {
            self.state.borrow_mut().canonical.insert((part.try_into().unwrap(), BASE_MODULUS));
        }
        (BigUint { limbs: output[..4].to_vec() }, BigUint { limbs: output[4..].to_vec() })
    }
    pub(crate) fn fp_mul_const(&self, id: FrobFpId, value: &BigUint) -> BigUint {
        assert_eq!(value.limbs.len(), 4);
        let inputs = value.limbs.clone();
        let constants = inputs
            .iter()
            .map(|&i| self.state.borrow().values[i])
            .collect::<Option<Vec<_>>>();
        let output = if let Some(v) = constants.filter(|v| integer(v) < integer(&BASE_MODULUS)) {
            let fixed: [u64; 4] = v.try_into().unwrap();
            FpMulConstTable::evaluate_fixed(id, &fixed)
                .into_iter()
                .map(|x| self.add_constant_64(x))
                .collect()
        } else {
            self.emit(OpKind::FpMulConst(id), inputs, 4)
        };
        self.state
            .borrow_mut()
            .canonical
            .insert((output.clone().try_into().unwrap(), BASE_MODULUS));
        BigUint { limbs: output }
    }
    pub(crate) fn fp2_frobenius(&self, id: FrobFp2Id, values: [&BigUint; 2]) -> (BigUint, BigUint) {
        for v in values {
            assert_eq!(v.limbs.len(), 4);
        }
        let inputs = values
            .iter()
            .flat_map(|v| v.limbs.iter().copied())
            .collect::<Vec<_>>();
        let constants = inputs
            .iter()
            .map(|&i| self.state.borrow().values[i])
            .collect::<Option<Vec<_>>>();
        let output = if let Some(v) = constants.filter(|v| {
            v.chunks_exact(4)
                .all(|x| integer(x) < integer(&BASE_MODULUS))
        }) {
            let fixed: [u64; 8] = v.try_into().unwrap();
            Fp2FrobeniusTable::evaluate_fixed(id, &fixed)
                .into_iter()
                .map(|x| self.add_constant_64(x))
                .collect()
        } else {
            self.emit(OpKind::Fp2Frobenius(id), inputs, 8)
        };
        for part in output.chunks_exact(4) {
            self.state
                .borrow_mut()
                .canonical
                .insert((part.try_into().unwrap(), BASE_MODULUS));
        }
        (
            BigUint {
                limbs: output[..4].to_vec(),
            },
            BigUint {
                limbs: output[4..].to_vec(),
            },
        )
    }
    /// Exact linear relation of `kind` over canonical Fq elements; canonical
    /// constants fold natively.
    pub(crate) fn linear(&self, kind: OpKind, values: &[&BigUint]) -> Vec<BigUint> {
        let (count, outputs) = kind.linear().expect("linear relation kind");
        assert_eq!(values.len(), count);
        for v in values { assert_eq!(v.limbs.len(), 4); }
        let inputs = values.iter().flat_map(|v| v.limbs.iter().copied()).collect::<Vec<_>>();
        let constants = inputs.iter().map(|&i| self.state.borrow().values[i]).collect::<Option<Vec<_>>>();
        let output = if let Some(v) = constants.filter(|v| v.chunks_exact(4)
            .all(|x| integer(x) < integer(&BASE_MODULUS))) {
            LinearTable::evaluate(count, outputs, &v).into_iter().map(|x| self.add_constant_64(x)).collect()
        } else {
            self.emit(kind, inputs, 4 * outputs.len())
        };
        output.chunks_exact(4).map(|part| {
            self.state.borrow_mut().canonical.insert((part.try_into().unwrap(), BASE_MODULUS));
            BigUint { limbs: part.to_vec() }
        }).collect()
    }
    #[cfg(test)]
    pub(crate) fn operation_counts(&self) -> HashMap<OpKind, usize> {
        let mut counts = HashMap::new();
        for op in &self.state.borrow().ops {
            *counts.entry(op.kind).or_insert(0) += 1;
        }
        counts
    }
    pub fn build(self) -> Trace {
        let s = self.state.into_inner();
        Trace {
            values: s.values,
            public: s.public,
            ops: s.ops,
        }
    }
}
pub struct PrimeField {
    modulus: [u64; 4],
}
impl PrimeField {
    pub fn new(_: &CircuitBuilder, modulus: [u64; 4]) -> Self {
        assert!(modulus == BASE_MODULUS || modulus == SCALAR_MODULUS);
        Self { modulus }
    }
    pub fn assert_canonical(&self, b: &CircuitBuilder, v: &BigUint) {
        let key = (v.limbs.clone().try_into().unwrap(), self.modulus);
        if b.state.borrow_mut().canonical.insert(key) {
            b.emit(
                OpKind::Word(if self.modulus == BASE_MODULUS {
                    WordKind::RangeQ
                } else {
                    WordKind::RangeR
                }),
                v.limbs.clone(),
                0,
            );
        }
    }
    fn op(&self, b: &CircuitBuilder, k: OpKind, a: &BigUint, c: Option<&BigUint>) -> BigUint {
        assert_eq!(a.limbs.len(), 4);
        if let Some(c) = c {
            assert_eq!(c.limbs.len(), 4);
        }
        let mut inputs = a.limbs.clone();
        if let Some(c) = c {
            inputs.extend(&c.limbs);
        }
        let constants = inputs
            .iter()
            .map(|&i| b.state.borrow().values[i])
            .collect::<Option<Vec<_>>>()
            .filter(|v| {
                let p = integer(&self.modulus);
                v.chunks(4).all(|v| integer(v) < p)
                    && (k != OpKind::InverseFq || integer(v) != Integer::ZERO)
            });
        let limbs = if let Some(v) = constants {
            field_eval(k, &v)
                .into_iter()
                .map(|v| b.add_constant_64(v))
                .collect()
        } else {
            b.emit(k, inputs, 4)
        };
        let result = BigUint { limbs };
        b.state
            .borrow_mut()
            .canonical
            .insert((result.limbs.clone().try_into().unwrap(), self.modulus));
        result
    }
    pub fn add(&self, b: &CircuitBuilder, a: &BigUint, c: &BigUint) -> BigUint {
        self.op(
            b,
            OpKind::Field(FieldModulus::from_limbs(self.modulus), Kind::Add),
            a,
            Some(c),
        )
    }
    pub fn sub(&self, b: &CircuitBuilder, a: &BigUint, c: &BigUint) -> BigUint {
        self.op(
            b,
            OpKind::Field(FieldModulus::from_limbs(self.modulus), Kind::Sub),
            a,
            Some(c),
        )
    }
    pub fn mul(&self, b: &CircuitBuilder, a: &BigUint, c: &BigUint) -> BigUint {
        self.op(
            b,
            OpKind::Field(FieldModulus::from_limbs(self.modulus), Kind::Mul),
            a,
            Some(c),
        )
    }
    pub fn inverse(&self, b: &CircuitBuilder, a: &BigUint) -> BigUint {
        assert_eq!(self.modulus, BASE_MODULUS, "inverse is Fq only");
        self.op(b, OpKind::InverseFq, a, None)
    }
}
pub fn select(b: &CircuitBuilder, c: Wire, a: &BigUint, d: &BigUint) -> BigUint {
    BigUint {
        limbs: a
            .limbs
            .iter()
            .zip(&d.limbs)
            .map(|(&a, &d)| b.select(c, a, d))
            .collect(),
    }
}
pub(crate) fn integer(v: &[u64]) -> Integer {
    Integer::from_bytes_le(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
}
pub(crate) fn limbs(v: Integer) -> Vec<u64> {
    let mut v = v.to_u64_digits();
    v.resize(4, 0);
    v
}
// Four-limb addition modulo 2^256; also used to repair a wrapped subtraction.
fn add_limbs(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut out = [0; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let sum = u128::from(a[i]) + u128::from(b[i]) + carry;
        out[i] = sum as u64;
        carry = sum >> 64;
    }
    out
}
fn sub_limbs(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
    let mut out = [0; 4];
    let mut borrow = false;
    for i in 0..4 {
        let (word, first) = a[i].overflowing_sub(b[i]);
        let (word, second) = word.overflowing_sub(u64::from(borrow));
        out[i] = word;
        borrow = first || second;
    }
    (out, borrow)
}
#[inline]
fn field_eval_limbs(k: OpKind, a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    match k {
        OpKind::Field(modulus, Kind::Add) => {
            let p = modulus.limbs();
            let a = reduce_limbs(a, p);
            let b = reduce_limbs(b, p);
            // Both registered p < 2^254: a+b < 2p < 2^255, no lost carry.
            let sum = add_limbs(&a, &b);
            let (reduced, borrow) = sub_limbs(&sum, &p);
            if borrow { sum } else { reduced }
        }
        OpKind::Field(modulus, Kind::Sub) => {
            let p = modulus.limbs();
            let a = reduce_limbs(a, p);
            let b = reduce_limbs(b, p);
            let (difference, borrow) = sub_limbs(&a, &b);
            // If a<b, (2^256+a-b+p) mod 2^256 = a-b+p in [0,p).
            if borrow { add_limbs(&difference, &p) } else { difference }
        }
        OpKind::Field(FieldModulus::Base, Kind::Mul) => {
            fq_mul_std(
                reduce_limbs(a, BASE_MODULUS),
                reduce_limbs(b, BASE_MODULUS),
            )
        }
        OpKind::Field(FieldModulus::Scalar, Kind::Mul) => {
            fr_mul_std(
                reduce_limbs(a, SCALAR_MODULUS),
                reduce_limbs(b, SCALAR_MODULUS),
            )
        }
        OpKind::InverseFq => {
            let fa = Fq::from_bigint(BigInt::new(reduce_limbs(a, BASE_MODULUS))).expect("reduced");
            fa.inverse().map_or([0; 4], |x| x.into_bigint().0)
        }
        _ => unreachable!(),
    }
}
fn field_eval(k: OpKind, v: &[u64]) -> Vec<u64> {
    let a: [u64; 4] = v[..4].try_into().unwrap();
    let b: [u64; 4] = if k == OpKind::InverseFq {
        assert_eq!(v.len(), 4);
        [0; 4]
    } else {
        assert_eq!(v.len(), 8);
        v[4..8].try_into().unwrap()
    };
    field_eval_limbs(k, a, b).to_vec()
}
fn word_eval(k: WordKind, v: &[u64]) -> u64 {
    match k {
        WordKind::And => v[0] & v[1],
        WordKind::Or => v[0] | v[1],
        WordKind::Xor => v[0] ^ v[1],
        WordKind::Not => !v[0],
        WordKind::Eq => {
            if v[0] == v[1] {
                u64::MAX
            } else {
                0
            }
        }
        WordKind::Shl => v[0].wrapping_shl(v[1] as u32),
        WordKind::Select => {
            if v[0] >> 63 == 1 {
                v[1]
            } else {
                v[2]
            }
        }
        _ => 0,
    }
}
pub struct Trace {
    pub(crate) values: Vec<Option<u64>>,
    pub public: Vec<Wire>,
    pub ops: Vec<Operation>,
}
impl Trace {
    pub fn new_witness_filler(&self) -> WitnessFiller {
        self.values.iter().map(|v| v.unwrap_or(0)).collect()
    }
    pub fn populate_wire_witness(&self, w: &mut WitnessFiller) {
        for op in &self.ops {
            let ins = &op.inputs;
            let outs = &op.outputs;
            match op.kind {
                OpKind::Word(WordKind::Select) => {
                    let cond = w[ins[0]];
                    w[outs[0]] = if cond >> 63 == 1 { w[ins[1]] } else { w[ins[2]] };
                }
                OpKind::Word(WordKind::Xor) => {
                    w[outs[0]] = w[ins[0]] ^ w[ins[1]];
                }
                OpKind::Word(WordKind::And) => {
                    w[outs[0]] = w[ins[0]] & w[ins[1]];
                }
                OpKind::Word(WordKind::Or) => {
                    w[outs[0]] = w[ins[0]] | w[ins[1]];
                }
                OpKind::Word(WordKind::Not) => {
                    w[outs[0]] = !w[ins[0]];
                }
                OpKind::Word(WordKind::Eq) => {
                    w[outs[0]] = if w[ins[0]] == w[ins[1]] { u64::MAX } else { 0 };
                }
                OpKind::Word(WordKind::Shl) => {
                    w[outs[0]] = w[ins[0]].wrapping_shl(w[ins[1]] as u32);
                }
                OpKind::Word(
                    WordKind::AssertEq
                    | WordKind::AssertEqCond
                    | WordKind::RangeQ
                    | WordKind::RangeR,
                )
                | OpKind::Bridge => {}
                OpKind::Word(WordKind::ScalarSplit) => {
                    let v: [u64; 4] = std::array::from_fn(|j| w[ins[j]]);
                    let a = integer(&v);
                    let d = Integer::from(SCALAR_SPLIT_D);
                    let q = &a / &d;
                    let r = a - &q * &d;
                    for j in 0..4 {
                        w[outs[j]] = 0;
                        w[outs[4 + j]] = 0;
                    }
                    for (j, word) in q.iter_u64_digits().take(4).enumerate() {
                        w[outs[j]] = word;
                    }
                    for (j, word) in r.iter_u64_digits().take(4).enumerate() {
                        w[outs[4 + j]] = word;
                    }
                }
                OpKind::Field(_, _) => {
                    let a: [u64; 4] = std::array::from_fn(|j| w[ins[j]]);
                    let b: [u64; 4] = std::array::from_fn(|j| w[ins[4 + j]]);
                    let out = field_eval_limbs(op.kind, a, b);
                    for j in 0..4 {
                        w[outs[j]] = out[j];
                    }
                }
                OpKind::InverseFq => {
                    let a: [u64; 4] = std::array::from_fn(|j| w[ins[j]]);
                    let out = field_eval_limbs(OpKind::InverseFq, a, [0; 4]);
                    for j in 0..4 {
                        w[outs[j]] = out[j];
                    }
                }
                OpKind::Fp2Mul => {
                    let v: [u64; 16] = std::array::from_fn(|j| w[ins[j]]);
                    let out = crate::tables::Fp2MulTable::evaluate_fixed(&v);
                    for j in 0..8 {
                        w[outs[j]] = out[j];
                    }
                }
                OpKind::Fp2Nonresidue => {
                    let v: [u64; 8] = std::array::from_fn(|j| w[ins[j]]);
                    let out = crate::tables::Fp2NonresidueTable::evaluate_fixed(&v);
                    for j in 0..8 {
                        w[outs[j]] = out[j];
                    }
                }
                OpKind::FpMulConst(id) => {
                    let v: [u64; 4] = std::array::from_fn(|j| w[ins[j]]);
                    let out = FpMulConstTable::evaluate_fixed(id, &v);
                    for j in 0..4 {
                        w[outs[j]] = out[j];
                    }
                }
                OpKind::Fp2Frobenius(id) => {
                    let v: [u64; 8] = std::array::from_fn(|j| w[ins[j]]);
                    let out = Fp2FrobeniusTable::evaluate_fixed(id, &v);
                    for j in 0..8 {
                        w[outs[j]] = out[j];
                    }
                }
                OpKind::WeightedMac => {
                    let rho = reduce_limbs(std::array::from_fn(|j| w[ins[j]]), SCALAR_MODULUS);
                    let x = reduce_limbs(std::array::from_fn(|j| w[ins[4 + j]]), SCALAR_MODULUS);
                    let t = reduce_limbs(std::array::from_fn(|j| w[ins[8 + j]]), SCALAR_MODULUS);
                    let prod = fr_mul_std(rho, x);
                    let out = (Fr::new_unchecked(BigInt::new(prod))
                        + Fr::new_unchecked(BigInt::new(t)))
                    .0
                    .0;
                    for j in 0..4 {
                        w[outs[j]] = out[j];
                    }
                }
                OpKind::Blake3 => {
                    let v: [u64; 14] = std::array::from_fn(|j| w[ins[j]]);
                    let out = crate::transcript::evaluate(&v);
                    for (&i, &val) in outs.iter().zip(&out) {
                        w[i] = val;
                    }
                }
                OpKind::Select16 => {
                    let index = ((w[ins[0]] >> 63) as usize)
                        | (((w[ins[1]] >> 63) as usize) << 1)
                        | (((w[ins[2]] >> 63) as usize) << 2)
                        | (((w[ins[3]] >> 63) as usize) << 3);
                    let base = 4 + 4 * index;
                    for j in 0..4 {
                        w[outs[j]] = w[ins[base + j]];
                    }
                }
                k => {
                    let (count, outputs) = k.linear().expect("linear relation kind");
                    let mut in_buf = [0u64; 64];
                    let n_in = 4 * count;
                    for j in 0..n_in {
                        in_buf[j] = w[ins[j]];
                    }
                    let mut out_buf = [0u64; 64];
                    let n_out = 4 * outputs.len();
                    LinearTable::evaluate_into(count, outputs, &in_buf[..n_in], &mut out_buf[..n_out]);
                    for j in 0..n_out {
                        w[outs[j]] = out_buf[j];
                    }
                }
            }
        }
    }
    /// Streams actual table equations; only one bounded row is resident at once.
    pub fn satisfies(&self, w: &WitnessFiller) -> bool {
        if w.len() != self.values.len()
            || self
                .values
                .iter()
                .zip(w)
                .any(|(c, &v)| c.is_some_and(|c| c != v))
        {
            return false;
        }
        let mut scalar = None;
        let mut fused = None;
        let mut nonresidue = None;
        let mut frob_fp = HashMap::new();
        let mut frob_fp2 = HashMap::new();
        let mut linear = HashMap::new();
        let mut select16 = None;
        let mut hash = None;
        let mut fields = HashMap::new();
        let mut words = HashMap::new();
        let mut checked = HashSet::new();
        // Equal table/IO tuples have identical generated rows. Check each once;
        // the production prover still commits every row and every copy edge.
        let ordered = self
            .ops
            .iter()
            .filter(|o| {
                matches!(
                    o.kind,
                    OpKind::Word(
                        WordKind::AssertEq
                            | WordKind::AssertEqCond
                            | WordKind::RangeQ
                            | WordKind::RangeR
                    )
                )
            })
            .chain(self.ops.iter().rev());
        for op in ordered {
            let inputs = op.inputs.iter().map(|&i| w[i]).collect::<Vec<_>>();
            let outputs = op.outputs.iter().map(|&i| w[i]).collect::<Vec<_>>();
            if !checked.insert((
                op.kind,
                inputs.iter().chain(&outputs).copied().collect::<Vec<_>>(),
            )) {
                continue;
            }
            let valid = match op.kind {
                OpKind::Fp2Mul => {
                    let table = fused.get_or_insert_with(crate::tables::Fp2MulTable::new);
                    table.table.satisfies(&table.witness(&inputs, &outputs))
                }
                OpKind::Fp2Nonresidue => {
                    let table = nonresidue.get_or_insert_with(crate::tables::Fp2NonresidueTable::new);
                    table.table.satisfies(&table.witness(&inputs, &outputs))
                }
                OpKind::FpMulConst(id) => {
                    let table = frob_fp
                        .entry(id)
                        .or_insert_with(|| FpMulConstTable::new(id));
                    table.table.satisfies(&table.witness(&inputs, &outputs))
                }
                OpKind::Fp2Frobenius(id) => {
                    let table = frob_fp2
                        .entry(id)
                        .or_insert_with(|| Fp2FrobeniusTable::new(id));
                    table.table.satisfies(&table.witness(&inputs, &outputs))
                }
                k if k.linear().is_some() => {
                    let table = linear.entry(k).or_insert_with(|| {
                        let (count, outputs) = k.linear().unwrap();
                        LinearTable::new(count, outputs)
                    });
                    table.table.satisfies(&table.witness(&inputs, &outputs))
                }
                OpKind::Select16 => {
                    let table = select16.get_or_insert_with(crate::tables::Select16Table::new);
                    table.table.satisfies(&table.witness(&inputs, &outputs))
                }
                OpKind::WeightedMac => {
                    let table = scalar.get_or_insert_with(crate::weighted_scalar::ScalarTable::new);
                    table.table.satisfies(&table.witness(&inputs, &outputs))
                }
                OpKind::Blake3 => {
                    let table = hash.get_or_insert_with(crate::transcript::hash_table);
                    table.satisfies(&crate::transcript::compression_row(&inputs, Some(&outputs)))
                }
                OpKind::Bridge => unreachable!("bridge lowering belongs to backend"),
                OpKind::Word(k) => {
                    let table = words.entry(k).or_insert_with(|| WordTable::new(k));
                    let z = table.witness(&inputs, &outputs);
                    table.table.satisfies(&z)
                }
                k => {
                    let (modulus, kind) = match k {
                        OpKind::Field(modulus, kind) => (modulus, kind),
                        OpKind::InverseFq => (FieldModulus::Base, Kind::Mul),
                        _ => unreachable!(),
                    };
                    let table = fields
                        .entry((modulus, kind))
                        .or_insert_with(|| ArithmeticTable::new(kind, modulus.limbs()));
                    let a = integer(&inputs[..4]);
                    let b = if k == OpKind::InverseFq {
                        integer(&outputs)
                    } else {
                        integer(&inputs[4..])
                    };
                    let mut z = table.witness(&a, &b);
                    let r = if k == OpKind::InverseFq {
                        Integer::from(1u32)
                    } else {
                        integer(&outputs)
                    };
                    for i in 0..256 {
                        z[768 + i] = r.bit(i as u64);
                    }
                    table.satisfies(&z)
                }
            };
            if !valid {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
struct PopChunk {
    tag_start: usize,
    tag_end: usize,
    wire_start: usize,
}

enum PopStage {
    Sequential(PopChunk),
    Parallel(Vec<PopChunk>),
}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut u64);
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}
impl SendMutPtr {
    #[inline(always)]
    fn as_ptr(self) -> *mut u64 {
        self.0
    }
}

/// Compact, contiguous wire-population program built once per `CompiledTrace`.
/// Eliminates per-op `Vec<Wire>` heap pointer chases, skips no-op constraint ops,
/// validates every wire index at compile time, and schedules wide DAG levels in
/// parallel across Rayon threads with zero data races (verified SSA output wires).
pub(crate) struct FlatPopulate {
    num_wires: usize,
    nonzero_constants: Vec<(u32, u64)>,
    tags: Vec<u8>,
    wires: Vec<u32>,
    stages: Vec<PopStage>,
}

const POP_SELECT: u8 = 0;
const POP_XOR: u8 = 1;
const POP_AND: u8 = 2;
const POP_OR: u8 = 3;
const POP_NOT: u8 = 4;
const POP_EQ: u8 = 5;
const POP_SHL: u8 = 6;
const POP_SCALAR_SPLIT: u8 = 7;
const POP_BASE_ADD: u8 = 8;
const POP_BASE_SUB: u8 = 9;
const POP_BASE_MUL: u8 = 10;
const POP_SCALAR_ADD: u8 = 11;
const POP_SCALAR_SUB: u8 = 12;
const POP_SCALAR_MUL: u8 = 13;
const POP_INVERSE_FQ: u8 = 14;
const POP_FP2_MUL: u8 = 15;
const POP_FP2_NONRESIDUE: u8 = 16;
const POP_WEIGHTED_MAC: u8 = 17;
const POP_BLAKE3: u8 = 18;
const POP_SELECT16: u8 = 19;
const POP_FP6_EVAL: u8 = 20;
const POP_FP6_INTERP: u8 = 21;
const POP_CYC_SUMS: u8 = 22;
const POP_CYC_OUT: u8 = 23;
const POP_CYC_OUT_XI: u8 = 24;
const POP_FP_MUL_CONST_6_1_2: u8 = 25;
const POP_FP_MUL_CONST_6_1_4: u8 = 26;
const POP_FP2_FROB_6_1_1: u8 = 27;
const POP_FP2_FROB_6_2_1: u8 = 28;
const POP_FP2_FROB_12_1_1: u8 = 29;

impl FlatPopulate {
    pub(crate) fn new(trace: &Trace) -> Self {
        let num_wires = trace.values.len();
        assert!(num_wires <= u32::MAX as usize, "trace wire count exceeds u32");
        let mut nonzero_constants = Vec::new();
        for (i, &v) in trace.values.iter().enumerate() {
            if let Some(val) = v {
                if val != 0 {
                    nonzero_constants.push((i as u32, val));
                }
            }
        }
        let mut raw_ops: Vec<(u8, usize)> = Vec::with_capacity(trace.ops.len());
        let mut wire_depth = vec![0u32; num_wires];
        let mut wire_written = vec![false; num_wires];
        let mut wire_read = vec![false; num_wires];
        let mut op_depths: Vec<u32> = Vec::with_capacity(trace.ops.len());
        let mut max_depth = 0u32;
        let mut is_ssa = true;

        for (op_idx, op) in trace.ops.iter().enumerate() {
            let (tag, exp_in, exp_out) = match op.kind {
                OpKind::Word(
                    WordKind::AssertEq
                    | WordKind::AssertEqCond
                    | WordKind::RangeQ
                    | WordKind::RangeR,
                )
                | OpKind::Bridge => continue,
                OpKind::Word(WordKind::Select) => (POP_SELECT, 3, 1),
                OpKind::Word(WordKind::Xor) => (POP_XOR, 2, 1),
                OpKind::Word(WordKind::And) => (POP_AND, 2, 1),
                OpKind::Word(WordKind::Or) => (POP_OR, 2, 1),
                OpKind::Word(WordKind::Not) => (POP_NOT, 1, 1),
                OpKind::Word(WordKind::Eq) => (POP_EQ, 2, 1),
                OpKind::Word(WordKind::Shl) => (POP_SHL, 2, 1),
                OpKind::Word(WordKind::ScalarSplit) => (POP_SCALAR_SPLIT, 4, 8),
                OpKind::Field(FieldModulus::Base, Kind::Add) => (POP_BASE_ADD, 8, 4),
                OpKind::Field(FieldModulus::Base, Kind::Sub) => (POP_BASE_SUB, 8, 4),
                OpKind::Field(FieldModulus::Base, Kind::Mul) => (POP_BASE_MUL, 8, 4),
                OpKind::Field(FieldModulus::Scalar, Kind::Add) => (POP_SCALAR_ADD, 8, 4),
                OpKind::Field(FieldModulus::Scalar, Kind::Sub) => (POP_SCALAR_SUB, 8, 4),
                OpKind::Field(FieldModulus::Scalar, Kind::Mul) => (POP_SCALAR_MUL, 8, 4),
                OpKind::InverseFq => (POP_INVERSE_FQ, 4, 4),
                OpKind::Fp2Mul => (POP_FP2_MUL, 16, 8),
                OpKind::Fp2Nonresidue => (POP_FP2_NONRESIDUE, 8, 8),
                OpKind::WeightedMac => (POP_WEIGHTED_MAC, 12, 4),
                OpKind::Blake3 => (POP_BLAKE3, 14, 8),
                OpKind::Select16 => (POP_SELECT16, 68, 4),
                OpKind::Fp6Evaluate => (POP_FP6_EVAL, 24, 24),
                OpKind::Fp6Interpolate => (POP_FP6_INTERP, 40, 24),
                OpKind::CyclotomicSums => (POP_CYC_SUMS, 16, 16),
                OpKind::CyclotomicOutputs => (POP_CYC_OUT, 32, 16),
                OpKind::CyclotomicOutputsXi => (POP_CYC_OUT_XI, 32, 16),
                OpKind::FpMulConst(FrobFpId::Fp6C1_2) => (POP_FP_MUL_CONST_6_1_2, 4, 4),
                OpKind::FpMulConst(FrobFpId::Fp6C1_4) => (POP_FP_MUL_CONST_6_1_4, 4, 4),
                OpKind::Fp2Frobenius(FrobFp2Id::Fp6C1_1) => (POP_FP2_FROB_6_1_1, 8, 8),
                OpKind::Fp2Frobenius(FrobFp2Id::Fp6C2_1) => (POP_FP2_FROB_6_2_1, 8, 8),
                OpKind::Fp2Frobenius(FrobFp2Id::Fp12C1_1) => (POP_FP2_FROB_12_1_1, 8, 8),
            };
            assert_eq!(op.inputs.len(), exp_in);
            assert_eq!(op.outputs.len(), exp_out);
            let mut d = 0u32;
            for &idx in &op.inputs {
                assert!(idx < num_wires);
                wire_read[idx] = true;
                d = d.max(wire_depth[idx]);
            }
            d += 1;
            for &idx in &op.outputs {
                assert!(idx < num_wires);
                if wire_written[idx] || wire_read[idx] {
                    is_ssa = false;
                }
                wire_written[idx] = true;
                wire_depth[idx] = d;
            }
            max_depth = max_depth.max(d);
            raw_ops.push((tag, op_idx));
            op_depths.push(d);
        }

        let mut tags = Vec::with_capacity(raw_ops.len());
        let mut wires = Vec::new();
        let mut stages = Vec::new();

        if !is_ssa || raw_ops.len() < 128 {
            for &(tag, op_idx) in &raw_ops {
                let op = &trace.ops[op_idx];
                tags.push(tag);
                for &idx in op.inputs.iter().chain(&op.outputs) {
                    wires.push(idx as u32);
                }
            }
            if !tags.is_empty() {
                stages.push(PopStage::Sequential(PopChunk {
                    tag_start: 0,
                    tag_end: tags.len(),
                    wire_start: 0,
                }));
            }
        } else {
            let mut level_counts = vec![0usize; max_depth as usize + 1];
            for &d in &op_depths {
                level_counts[d as usize] += 1;
            }
            let mut level_offs = vec![0usize; max_depth as usize + 2];
            for d in 1..=max_depth as usize {
                level_offs[d + 1] = level_offs[d] + level_counts[d];
            }
            let mut level_cursors = level_offs[..=max_depth as usize].to_vec();
            let mut ordered = vec![(0u8, 0usize); raw_ops.len()];
            for (&entry, &d) in raw_ops.iter().zip(&op_depths) {
                let pos = level_cursors[d as usize];
                ordered[pos] = entry;
                level_cursors[d as usize] = pos + 1;
            }

            const PAR_LEVEL_MIN: usize = 64;
            let mut pending_seq: Option<PopChunk> = None;

            for d in 1..=max_depth as usize {
                let lo = level_offs[d];
                let hi = level_offs[d + 1];
                let count = hi - lo;
                if count == 0 {
                    continue;
                }
                if count < PAR_LEVEL_MIN {
                    let t0 = tags.len();
                    let w0 = wires.len();
                    for &(tag, op_idx) in &ordered[lo..hi] {
                        let op = &trace.ops[op_idx];
                        tags.push(tag);
                        for &idx in op.inputs.iter().chain(&op.outputs) {
                            wires.push(idx as u32);
                        }
                    }
                    match &mut pending_seq {
                        Some(chunk) => chunk.tag_end = tags.len(),
                        None => {
                            pending_seq = Some(PopChunk {
                                tag_start: t0,
                                tag_end: tags.len(),
                                wire_start: w0,
                            });
                        }
                    }
                } else {
                    if let Some(seq) = pending_seq.take() {
                        stages.push(PopStage::Sequential(seq));
                    }
                    let num_chunks = (count / 32).clamp(2, 64);
                    let chunk_size = count.div_ceil(num_chunks);
                    let mut chunks = Vec::with_capacity(num_chunks);
                    let mut pos = lo;
                    while pos < hi {
                        let end = (pos + chunk_size).min(hi);
                        let t0 = tags.len();
                        let w0 = wires.len();
                        for &(tag, op_idx) in &ordered[pos..end] {
                            let op = &trace.ops[op_idx];
                            tags.push(tag);
                            for &idx in op.inputs.iter().chain(&op.outputs) {
                                wires.push(idx as u32);
                            }
                        }
                        chunks.push(PopChunk {
                            tag_start: t0,
                            tag_end: tags.len(),
                            wire_start: w0,
                        });
                        pos = end;
                    }
                    stages.push(PopStage::Parallel(chunks));
                }
            }
            if let Some(seq) = pending_seq.take() {
                stages.push(PopStage::Sequential(seq));
            }
        }
        Self {
            num_wires,
            nonzero_constants,
            tags,
            wires,
            stages,
        }
    }

    pub(crate) fn new_witness_filler(&self) -> WitnessFiller {
        use rayon::prelude::*;
        let mut w = vec![0u64; self.num_wires];
        if self.num_wires >= 65_536 {
            w.par_chunks_mut(1 << 16).for_each(|chunk| chunk.fill(0));
        }
        for &(idx, val) in &self.nonzero_constants {
            w[idx as usize] = val;
        }
        w
    }

    pub(crate) fn populate_wire_witness(&self, w: &mut WitnessFiller) {
        use rayon::prelude::*;
        assert!(w.len() >= self.num_wires);
        let wp = SendMutPtr(w.as_mut_ptr());
        for stage in &self.stages {
            match stage {
                PopStage::Sequential(c) => unsafe {
                    Self::exec_range(
                        wp.0,
                        &self.tags[c.tag_start..c.tag_end],
                        self.wires.as_ptr().add(c.wire_start),
                    );
                },
                PopStage::Parallel(chunks) => {
                    chunks.par_iter().for_each(|c| unsafe {
                        Self::exec_range(
                            wp.as_ptr(),
                            &self.tags[c.tag_start..c.tag_end],
                            self.wires.as_ptr().add(c.wire_start),
                        );
                    });
                }
            }
        }
    }

    #[inline(never)]
    unsafe fn exec_range(wp: *mut u64, tags: &[u8], mut cur: *const u32) {
        // SAFETY: Every wire index in `self.wires` was verified `< self.num_wires <= w.len()`,
        // and for parallel stages all inputs belong to strictly earlier topological levels
        // while all output wire indices are verified SSA-unique across the trace.
        unsafe {
            for &tag in tags {
                match tag {
                    POP_SELECT => {
                        let cond = *wp.add(*cur as usize);
                        let a = *wp.add(*cur.add(1) as usize);
                        let b = *wp.add(*cur.add(2) as usize);
                        *wp.add(*cur.add(3) as usize) = if cond >> 63 == 1 { a } else { b };
                        cur = cur.add(4);
                    }
                    POP_XOR => {
                        let a = *wp.add(*cur as usize);
                        let b = *wp.add(*cur.add(1) as usize);
                        *wp.add(*cur.add(2) as usize) = a ^ b;
                        cur = cur.add(3);
                    }
                    POP_AND => {
                        let a = *wp.add(*cur as usize);
                        let b = *wp.add(*cur.add(1) as usize);
                        *wp.add(*cur.add(2) as usize) = a & b;
                        cur = cur.add(3);
                    }
                    POP_OR => {
                        let a = *wp.add(*cur as usize);
                        let b = *wp.add(*cur.add(1) as usize);
                        *wp.add(*cur.add(2) as usize) = a | b;
                        cur = cur.add(3);
                    }
                    POP_NOT => {
                        let a = *wp.add(*cur as usize);
                        *wp.add(*cur.add(1) as usize) = !a;
                        cur = cur.add(2);
                    }
                    POP_EQ => {
                        let a = *wp.add(*cur as usize);
                        let b = *wp.add(*cur.add(1) as usize);
                        *wp.add(*cur.add(2) as usize) = if a == b { u64::MAX } else { 0 };
                        cur = cur.add(3);
                    }
                    POP_SHL => {
                        let a = *wp.add(*cur as usize);
                        let b = *wp.add(*cur.add(1) as usize);
                        *wp.add(*cur.add(2) as usize) = a.wrapping_shl(b as u32);
                        cur = cur.add(3);
                    }
                    POP_BASE_ADD => {
                        let a: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let b: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(4 + j) as usize));
                        let out = field_eval_limbs(OpKind::Field(FieldModulus::Base, Kind::Add), a, b);
                        for j in 0..4 {
                            *wp.add(*cur.add(8 + j) as usize) = out[j];
                        }
                        cur = cur.add(12);
                    }
                    POP_BASE_SUB => {
                        let a: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let b: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(4 + j) as usize));
                        let out = field_eval_limbs(OpKind::Field(FieldModulus::Base, Kind::Sub), a, b);
                        for j in 0..4 {
                            *wp.add(*cur.add(8 + j) as usize) = out[j];
                        }
                        cur = cur.add(12);
                    }
                    POP_BASE_MUL => {
                        let a: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let b: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(4 + j) as usize));
                        let out = fq_mul_std(
                            reduce_limbs(a, BASE_MODULUS),
                            reduce_limbs(b, BASE_MODULUS),
                        );
                        for j in 0..4 {
                            *wp.add(*cur.add(8 + j) as usize) = out[j];
                        }
                        cur = cur.add(12);
                    }
                    POP_SCALAR_ADD => {
                        let a: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let b: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(4 + j) as usize));
                        let out =
                            field_eval_limbs(OpKind::Field(FieldModulus::Scalar, Kind::Add), a, b);
                        for j in 0..4 {
                            *wp.add(*cur.add(8 + j) as usize) = out[j];
                        }
                        cur = cur.add(12);
                    }
                    POP_SCALAR_SUB => {
                        let a: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let b: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(4 + j) as usize));
                        let out =
                            field_eval_limbs(OpKind::Field(FieldModulus::Scalar, Kind::Sub), a, b);
                        for j in 0..4 {
                            *wp.add(*cur.add(8 + j) as usize) = out[j];
                        }
                        cur = cur.add(12);
                    }
                    POP_SCALAR_MUL => {
                        let a: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let b: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(4 + j) as usize));
                        let out = fr_mul_std(
                            reduce_limbs(a, SCALAR_MODULUS),
                            reduce_limbs(b, SCALAR_MODULUS),
                        );
                        for j in 0..4 {
                            *wp.add(*cur.add(8 + j) as usize) = out[j];
                        }
                        cur = cur.add(12);
                    }
                    POP_INVERSE_FQ => {
                        let a: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let out = field_eval_limbs(OpKind::InverseFq, a, [0; 4]);
                        for j in 0..4 {
                            *wp.add(*cur.add(4 + j) as usize) = out[j];
                        }
                        cur = cur.add(8);
                    }
                    POP_FP2_MUL => {
                        let v: [u64; 16] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let out = crate::tables::Fp2MulTable::evaluate_fixed(&v);
                        for j in 0..8 {
                            *wp.add(*cur.add(16 + j) as usize) = out[j];
                        }
                        cur = cur.add(24);
                    }
                    POP_FP2_NONRESIDUE => {
                        let v: [u64; 8] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let out = crate::tables::Fp2NonresidueTable::evaluate_fixed(&v);
                        for j in 0..8 {
                            *wp.add(*cur.add(8 + j) as usize) = out[j];
                        }
                        cur = cur.add(16);
                    }
                    POP_FP_MUL_CONST_6_1_2 | POP_FP_MUL_CONST_6_1_4 => {
                        let id = if tag == POP_FP_MUL_CONST_6_1_2 {
                            FrobFpId::Fp6C1_2
                        } else {
                            FrobFpId::Fp6C1_4
                        };
                        let v: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let out = FpMulConstTable::evaluate_fixed(id, &v);
                        for j in 0..4 {
                            *wp.add(*cur.add(4 + j) as usize) = out[j];
                        }
                        cur = cur.add(8);
                    }
                    POP_FP2_FROB_6_1_1 | POP_FP2_FROB_6_2_1 | POP_FP2_FROB_12_1_1 => {
                        let id = match tag {
                            POP_FP2_FROB_6_1_1 => FrobFp2Id::Fp6C1_1,
                            POP_FP2_FROB_6_2_1 => FrobFp2Id::Fp6C2_1,
                            _ => FrobFp2Id::Fp12C1_1,
                        };
                        let v: [u64; 8] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let out = Fp2FrobeniusTable::evaluate_fixed(id, &v);
                        for j in 0..8 {
                            *wp.add(*cur.add(8 + j) as usize) = out[j];
                        }
                        cur = cur.add(16);
                    }
                    POP_WEIGHTED_MAC => {
                        let rho = reduce_limbs(
                            std::array::from_fn(|j| *wp.add(*cur.add(j) as usize)),
                            SCALAR_MODULUS,
                        );
                        let x = reduce_limbs(
                            std::array::from_fn(|j| *wp.add(*cur.add(4 + j) as usize)),
                            SCALAR_MODULUS,
                        );
                        let t = reduce_limbs(
                            std::array::from_fn(|j| *wp.add(*cur.add(8 + j) as usize)),
                            SCALAR_MODULUS,
                        );
                        let prod = fr_mul_std(rho, x);
                        let out = (Fr::new_unchecked(BigInt::new(prod))
                            + Fr::new_unchecked(BigInt::new(t)))
                        .0
                        .0;
                        for j in 0..4 {
                            *wp.add(*cur.add(12 + j) as usize) = out[j];
                        }
                        cur = cur.add(16);
                    }
                    POP_BLAKE3 => {
                        let v: [u64; 14] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let out = crate::transcript::evaluate(&v);
                        for j in 0..8 {
                            *wp.add(*cur.add(14 + j) as usize) = out[j];
                        }
                        cur = cur.add(22);
                    }
                    POP_SELECT16 => {
                        let index = ((*wp.add(*cur as usize) >> 63) as usize)
                            | (((*wp.add(*cur.add(1) as usize) >> 63) as usize) << 1)
                            | (((*wp.add(*cur.add(2) as usize) >> 63) as usize) << 2)
                            | (((*wp.add(*cur.add(3) as usize) >> 63) as usize) << 3);
                        let base = 4 + 4 * index;
                        for j in 0..4 {
                            *wp.add(*cur.add(68 + j) as usize) = *wp.add(*cur.add(base + j) as usize);
                        }
                        cur = cur.add(72);
                    }
                    POP_FP6_EVAL => {
                        let in_buf: [u64; 24] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let mut out_buf = [0u64; 24];
                        LinearTable::evaluate_into(
                            6,
                            &crate::tables::FP6_EVALUATION,
                            &in_buf,
                            &mut out_buf,
                        );
                        for j in 0..24 {
                            *wp.add(*cur.add(24 + j) as usize) = out_buf[j];
                        }
                        cur = cur.add(48);
                    }
                    POP_FP6_INTERP => {
                        let in_buf: [u64; 40] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let mut out_buf = [0u64; 24];
                        LinearTable::evaluate_into(
                            10,
                            &crate::tables::FP6_INTERPOLATION,
                            &in_buf,
                            &mut out_buf,
                        );
                        for j in 0..24 {
                            *wp.add(*cur.add(40 + j) as usize) = out_buf[j];
                        }
                        cur = cur.add(64);
                    }
                    POP_CYC_SUMS => {
                        let in_buf: [u64; 16] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let mut out_buf = [0u64; 16];
                        LinearTable::evaluate_into(
                            4,
                            &crate::tables::CYCLOTOMIC_SUMS,
                            &in_buf,
                            &mut out_buf,
                        );
                        for j in 0..16 {
                            *wp.add(*cur.add(16 + j) as usize) = out_buf[j];
                        }
                        cur = cur.add(32);
                    }
                    POP_CYC_OUT => {
                        let in_buf: [u64; 32] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let mut out_buf = [0u64; 16];
                        LinearTable::evaluate_into(
                            8,
                            &crate::tables::CYCLOTOMIC_OUTPUTS,
                            &in_buf,
                            &mut out_buf,
                        );
                        for j in 0..16 {
                            *wp.add(*cur.add(32 + j) as usize) = out_buf[j];
                        }
                        cur = cur.add(48);
                    }
                    POP_CYC_OUT_XI => {
                        let in_buf: [u64; 32] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let mut out_buf = [0u64; 16];
                        LinearTable::evaluate_into(
                            8,
                            &crate::tables::CYCLOTOMIC_OUTPUTS_XI,
                            &in_buf,
                            &mut out_buf,
                        );
                        for j in 0..16 {
                            *wp.add(*cur.add(32 + j) as usize) = out_buf[j];
                        }
                        cur = cur.add(48);
                    }
                    POP_SCALAR_SPLIT => {
                        let v: [u64; 4] = std::array::from_fn(|j| *wp.add(*cur.add(j) as usize));
                        let a = integer(&v);
                        let d = Integer::from(SCALAR_SPLIT_D);
                        let q = &a / &d;
                        let r = a - &q * &d;
                        for j in 0..8 {
                            *wp.add(*cur.add(4 + j) as usize) = 0;
                        }
                        for (j, word) in q.iter_u64_digits().take(4).enumerate() {
                            *wp.add(*cur.add(4 + j) as usize) = word;
                        }
                        for (j, word) in r.iter_u64_digits().take(4).enumerate() {
                            *wp.add(*cur.add(8 + j) as usize) = word;
                        }
                        cur = cur.add(12);
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}
pub(crate) struct WordTable {
    pub table: BooleanTable,
    pub inputs: usize,
    pub outputs: usize,
}
impl WordTable {
    pub(crate) fn builder(k: WordKind) -> (BooleanBuilder, usize, usize) {
        let (n, o) = match k {
            WordKind::ScalarSplit => (4, 8),
            WordKind::Not => (1, 1),
            WordKind::Select => (3, 1),
            WordKind::AssertEq => (2, 0),
            WordKind::AssertEqCond => (3, 0),
            WordKind::RangeQ | WordKind::RangeR => (4, 0),
            _ => (2, 1),
        };
        let mut b = BooleanBuilder::new((n + o) * 128);
        let words = (0..n + o)
            .map(|j| (0..64).map(|i| vec![j * 128 + i]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        for j in 0..n + o {
            for i in 64..128 {
                b.gates[j * 128 + i] = Gate::Linear(vec![]);
            }
        }
        let expected = match k {
            WordKind::ScalarSplit => {
                let a = words[..4].concat();
                let q = words[4..8].concat();
                let rem = words[8..12].concat();
                b.canonical(&a, &SCALAR_MODULUS);
                for bit in q[128..].iter().chain(&rem[128..]) {
                    b.zero(bit.clone());
                }
                let d = [SCALAR_SPLIT_D as u64, (SCALAR_SPLIT_D >> 64) as u64, 0, 0];
                b.canonical(&rem, &d);
                let constant = (0..128).map(|i| if SCALAR_SPLIT_D >> i & 1 == 1 {
                    b.one()
                } else { vec![] }).collect::<Vec<_>>();
                let product = b.mul(&q[..128], &constant);
                // Both arithmetic operations constrain their terminal carry to zero.
                let sum = b.add(&product, &rem);
                for (actual, expected) in sum.iter().zip(&a) {
                    let diff = b.xor(actual, expected);
                    b.zero(diff);
                }
                vec![]
            }
            WordKind::RangeQ | WordKind::RangeR => {
                let a = words.concat();
                b.canonical(
                    &a,
                    &if k == WordKind::RangeQ {
                        BASE_MODULUS
                    } else {
                        SCALAR_MODULUS
                    },
                );
                vec![]
            }
            WordKind::AssertEq | WordKind::AssertEqCond => {
                for i in 0..64 {
                    let d = b.xor(&words[0][i], &words[1][i]);
                    let d = if k == WordKind::AssertEqCond {
                        b.and(&d, &words[2][63])
                    } else {
                        d
                    };
                    b.zero(d);
                }
                vec![]
            }
            WordKind::Eq => {
                let mut equal = b.one();
                for i in 0..64 {
                    let d = b.xor(&words[0][i], &words[1][i]);
                    let same = b.xor(&d, &b.one());
                    equal = b.and(&equal, &same);
                }
                vec![equal; 64]
            }
            WordKind::Shl => {
                for bit in &words[1][6..] {
                    b.zero(bit.clone());
                }
                let mut v = words[0].clone();
                for j in 0..6 {
                    let old = v.clone();
                    for i in 0..64 {
                        let shifted = if i >= 1 << j {
                            old[i - (1 << j)].clone()
                        } else {
                            vec![]
                        };
                        let diff = b.xor(&shifted, &old[i]);
                        let change = b.and(&diff, &words[1][j]);
                        v[i] = b.xor(&old[i], &change);
                    }
                }
                v
            }
            _ => (0..64)
                .map(|i| {
                    let a = &words[0][i];
                    match k {
                        WordKind::Not => b.xor(a, &b.one()),
                        WordKind::And => b.and(a, &words[1][i]),
                        WordKind::Xor => b.xor(a, &words[1][i]),
                        WordKind::Or => {
                            let d = b.xor(a, &words[1][i]);
                            let p = b.and(a, &words[1][i]);
                            b.xor(&d, &p)
                        }
                        WordKind::Select => {
                            let d = b.xor(&words[1][i], &words[2][i]);
                            let p = b.and(&words[0][63], &d);
                            b.xor(&words[2][i], &p)
                        }
                        _ => unreachable!(),
                    }
                })
                .collect::<Vec<Expr>>(),
        };
        if o == 1 {
            for (i, e) in expected.iter().enumerate() {
                let diff = b.xor(e, &words[n][i]);
                b.zero(diff);
            }
        }
        (b, n, o)
    }
    pub fn new(k: WordKind) -> Self {
        let (b, inputs, outputs) = Self::builder(k);
        Self {
            table: b.finish(),
            inputs,
            outputs,
        }
    }
    pub fn witness(&self, inputs: &[u64], outputs: &[u64]) -> Vec<bool> {
        let mut z = vec![false; self.table.r1cs.k()];
        for (j, &v) in inputs.iter().chain(outputs).enumerate() {
            for i in 0..64 {
                z[j * 128 + i] = (v >> i) & 1 == 1;
            }
        }
        self.table.fill(&mut z);
        z
    }
}

#[cfg(test)]
mod arithmetic_oracle_tests {
    use super::*;

    fn old_eval(k: OpKind, v: &[u64]) -> Vec<u64> {
        let modulus = match k {
            OpKind::Field(modulus, _) => modulus,
            OpKind::InverseFq => FieldModulus::Base,
            _ => unreachable!(),
        };
        let p = integer(&modulus.limbs());
        let a = integer(&v[..4]);
        let b = if v.len() > 4 { integer(&v[4..]) } else { Integer::ZERO };
        let out = match k {
            OpKind::Field(_, Kind::Add) => (a + b) % &p,
            OpKind::Field(_, Kind::Sub) => (a + &p - (b % &p)) % &p,
            OpKind::Field(_, Kind::Mul) => (a * b) % &p,
            OpKind::InverseFq => a.modpow(&(&p - 2u32), &p),
            _ => unreachable!(),
        };
        let mut words = out.to_u64_digits();
        words.resize(4, 0);
        words
    }

    #[test]
    fn populate_wire_witness_zero_alloc_on_hot_ops() {
        use cache_allocation::Counters;
        use std::hint::black_box;
        use crate::extension::{Context, Element, Fp2, Fp6};
        use ark_bn254::{Fq2, Fq6};

        let b = CircuitBuilder::new();
        let ctx = Context::new(&b);
        let fq = PrimeField::new(&b, BASE_MODULUS);
        let fr = PrimeField::new(&b, SCALAR_MODULUS);
        let w0 = BigUint::new_witness(&b, 1).limbs[0];
        let w1 = BigUint::new_witness(&b, 1).limbs[0];
        let w2 = BigUint::new_witness(&b, 1).limbs[0];
        let s = b.select(w0, w1, w2);
        let x = b.bxor(s, w1);
        let a = b.band(x, w2);
        let o = b.bor(a, w0);
        let n = b.bnot(o);
        let eq = b.icmp_eq(n, w1);
        let sh = b.shl(eq, 7);
        b.assert_eq("eq", sh, sh);
        let fa = BigUint::new_witness(&b, 4);
        let fb = BigUint::new_witness(&b, 4);
        fq.assert_canonical(&b, &fa);
        let _ = fq.mul(&b, &fa, &fb);
        let _ = fq.add(&b, &fa, &fb);
        let _ = fq.sub(&b, &fa, &fb);
        let _ = fq.inverse(&b, &fa);
        let ra = BigUint::new_witness(&b, 4);
        let rb = BigUint::new_witness(&b, 4);
        let rc = BigUint::new_witness(&b, 4);
        fr.assert_canonical(&b, &ra);
        let _ = fr.mul(&b, &ra, &rb);
        let _ = fr.add(&b, &ra, &rb);
        let _ = fr.sub(&b, &ra, &rb);
        let mac = b.weighted_mac(&ra, &rb, &rc);
        let fp2a = Fp2::input(&ctx);
        let fp2b = Fp2::input(&ctx);
        let fp2m = fp2a.mul(&ctx, &fp2b);
        let _ = fp2m.nonresidue(&ctx);
        let fp6a = Fp6::input(&ctx);
        let fp6b = Fp6::input(&ctx);
        let _ = fp6a.mul(&ctx, &fp6b);
        let sel_s = BigUint::new_witness(&b, 4);
        let sel_entries: [BigUint; 16] = std::array::from_fn(|_| BigUint::new_witness(&b, 4));
        let sel_refs: [&BigUint; 16] = std::array::from_fn(|i| &sel_entries[i]);
        let _ = b.select16(sel_s.limbs.clone().try_into().unwrap(), &sel_refs);
        let trace = b.build();

        let mut init = trace.new_witness_filler();
        init[w0] = 1u64 << 63;
        init[w1] = 0x1234_5678_9abc_def0;
        init[w2] = 0xfedc_ba98_7654_3210;
        fa.populate_limbs(&mut init, &[7, 1, 2, 3]);
        fb.populate_limbs(&mut init, &[13, 4, 5, 6]);
        ra.populate_limbs(&mut init, &[11, 0, 0, 0]);
        rb.populate_limbs(&mut init, &[17, 2, 3, 4]);
        rc.populate_limbs(&mut init, &[19, 5, 6, 7]);
        fp2a.populate(&mut init, Fq2::new(Fq::from(3u64), Fq::from(5u64)));
        fp2b.populate(&mut init, Fq2::new(Fq::from(19u64), Fq::from(23u64)));
        fp6a.populate(&mut init, Fq6::new(
            Fq2::new(Fq::from(2u64), Fq::from(3u64)),
            Fq2::new(Fq::from(5u64), Fq::from(7u64)),
            Fq2::new(Fq::from(11u64), Fq::from(13u64)),
        ));
        fp6b.populate(&mut init, Fq6::new(
            Fq2::new(Fq::from(17u64), Fq::from(19u64)),
            Fq2::new(Fq::from(23u64), Fq::from(29u64)),
            Fq2::new(Fq::from(31u64), Fq::from(37u64)),
        ));
        // Warm up OnceLock caches before measuring allocations.
        let mut warmup = init.clone();
        trace.populate_wire_witness(&mut warmup);
        assert!(trace.satisfies(&warmup));
        let mac_in: Vec<u64> = ra.limbs.iter().chain(&rb.limbs).chain(&rc.limbs).map(|&i| warmup[i]).collect();
        let mac_out: Vec<u64> = mac.limbs.iter().map(|&i| warmup[i]).collect();
        assert_eq!(mac_out, limbs(crate::weighted_scalar::ScalarTable::advice(&mac_in).1));

        let mut w = init.clone();
        Counters::default().begin();
        black_box(&trace).populate_wire_witness(black_box(&mut w));
        let counts = Counters::end();
        assert_eq!(counts.calls, 0, "hot populate_wire_witness ops must not allocate");
        assert_eq!(w, warmup);

        // Verify FlatPopulate matches Trace::populate_wire_witness bit-for-bit with zero allocations.
        let flat = FlatPopulate::new(&trace);
        let mut w_flat = init;
        Counters::default().begin();
        black_box(&flat).populate_wire_witness(black_box(&mut w_flat));
        let flat_counts = Counters::end();
        assert_eq!(flat_counts.calls, 0, "FlatPopulate hot ops must not allocate");
        assert_eq!(w_flat, warmup, "FlatPopulate must match Trace::populate_wire_witness bit-for-bit");
    }

    #[test]
    fn field_eval_matches_old_biguint_boundaries_and_inverse_zero() {
        for modulus in [FieldModulus::Base, FieldModulus::Scalar] {
            let p = integer(&modulus.limbs());
            let mut values = vec![Integer::ZERO, Integer::from(1u32), &p - 1u32,
                p.clone(), &p + 1u32, integer(&[u64::MAX; 4])];
            for bit in [64usize, 128, 192] {
                let carry = Integer::from(1u32) << bit;
                values.extend([&carry - 1u32, carry]);
            }
            for a in &values {
                for b in &values {
                    let input = [limbs(a.clone()), limbs(b.clone())].concat();
                    for kind in [Kind::Mul, Kind::Add, Kind::Sub] {
                        let k = OpKind::Field(modulus, kind);
                        assert_eq!(field_eval(k, &input), old_eval(k, &input),
                            "kind={kind:?}, modulus={modulus:?}, a={a}, b={b}");
                    }
                }
                if modulus == FieldModulus::Base {
                    let input = limbs(a.clone());
                    assert_eq!(field_eval(OpKind::InverseFq, &input), old_eval(OpKind::InverseFq, &input));
                }
            }
        }
        assert_eq!(field_eval(OpKind::InverseFq, &[0; 4]), vec![0; 4]);
    }

    #[test]
    fn populated_trace_preserves_inputs_and_rejects_invalid_supplied_outputs() {
        for modulus in [FieldModulus::Base, FieldModulus::Scalar] {
            let p = integer(&modulus.limbs());
            let mut kinds = vec![OpKind::Field(modulus, Kind::Mul),
                OpKind::Field(modulus, Kind::Add), OpKind::Field(modulus, Kind::Sub)];
            if modulus == FieldModulus::Base { kinds.push(OpKind::InverseFq); }
            for kind in kinds {
                let builder = CircuitBuilder::new();
                let a = BigUint::new_inout(&builder, 4);
                let b = BigUint::new_witness(&builder, 4);
                let mut input_wires = a.limbs.clone();
                if kind != OpKind::InverseFq { input_wires.extend(&b.limbs); }
                let output = builder.emit(kind, input_wires.clone(), 4);
                let trace = builder.build();
                for value in [Integer::ZERO, Integer::from(1u32), &p - 1u32, p.clone(), &p + 1u32] {
                    let mut witness = trace.new_witness_filler();
                    a.populate_limbs(&mut witness, &limbs(value.clone()));
                    b.populate_limbs(&mut witness, &[1, 0, 0, 0]);
                    let inputs = input_wires.iter().map(|&i| witness[i]).collect::<Vec<_>>();
                    trace.populate_wire_witness(&mut witness);
                    assert_eq!(input_wires.iter().map(|&i| witness[i]).collect::<Vec<_>>(), inputs);
                    let expected = old_eval(kind, &inputs);
                    assert_eq!(output.iter().map(|&i| witness[i]).collect::<Vec<_>>(), expected);
                    assert_eq!(trace.satisfies(&witness), value < p &&
                        (kind != OpKind::InverseFq || value != Integer::ZERO));
                    let result = integer(&expected);
                    for supplied in [(&result + 1u32) % &p, &result + &p] {
                        let mut bad = witness.clone();
                        for (&wire, word) in output.iter().zip(limbs(supplied)) { bad[wire] = word; }
                        assert!(!trace.satisfies(&bad), "kind={kind:?}, input={value}");
                    }
                }
            }
        }
    }

    #[test]
    fn unregistered_field_modulus_stays_rejected() {
        assert!(std::panic::catch_unwind(|| PrimeField::new(&CircuitBuilder::new(), [17, 0, 0, 0])).is_err());
        assert!(std::panic::catch_unwind(|| FieldModulus::from_limbs([17, 0, 0, 0])).is_err());
    }
}

#[cfg(test)]
mod sharing_tests {
    use super::*;

    #[test]
    fn hashes_stay_distinct_and_repeated_assertions_are_emitted_once() {
        let b = CircuitBuilder::new();
        let ports = BigUint::new_inout(&b, 14);
        let private = BigUint::new_witness(&b, 14);
        assert!(ports.limbs.iter().all(|wire| !private.limbs.contains(wire)));
        let first = b.compress(ports.limbs.clone());
        let second = b.compress(ports.limbs.clone());
        assert_ne!(first, second);
        let split = BigUint {
            limbs: private.limbs[..4].to_vec(),
        };
        let quotient = split.scalar_split(&b).0;
        for _ in 0..2 {
            b.assert_eq("same assertion", ports.limbs[0], private.limbs[0]);
            b.assert_eq("operands swapped", private.limbs[0], ports.limbs[0]);
            b.assert_eq_cond(
                "same condition",
                ports.limbs[1],
                private.limbs[1],
                ports.limbs[2],
            );
            b.assert_eq_cond(
                "operands swapped",
                private.limbs[1],
                ports.limbs[1],
                ports.limbs[2],
            );
            assert_eq!(split.scalar_split(&b).0.limbs, quotient.limbs);
        }
        // Different wires, including a different condition, stay separate operations.
        b.assert_eq("other wire", ports.limbs[0], private.limbs[1]);
        b.assert_eq_cond(
            "other condition",
            ports.limbs[1],
            private.limbs[1],
            ports.limbs[3],
        );
        let other = BigUint {
            limbs: private.limbs[4..8].to_vec(),
        };
        assert_ne!(other.scalar_split(&b).0.limbs, quotient.limbs);
        let trace = b.build();
        assert_eq!(trace.public, ports.limbs);
        let count = |kind| trace.ops.iter().filter(|op| op.kind == kind).count();
        assert_eq!(count(OpKind::Blake3), 2);
        assert_eq!(count(OpKind::Word(WordKind::AssertEq)), 2);
        assert_eq!(count(OpKind::Word(WordKind::AssertEqCond)), 2);
        assert_eq!(count(OpKind::Word(WordKind::ScalarSplit)), 2);
        assert_eq!(trace.ops.len(), 8);
    }

    #[test]
    fn select16_interns_and_folds_constants() {
        let b = CircuitBuilder::new();
        let sels = BigUint::new_witness(&b, 4);
        let entries: [BigUint; 16] = std::array::from_fn(|_| BigUint::new_witness(&b, 4));
        let refs: [&BigUint; 16] = std::array::from_fn(|i| &entries[i]);
        let s: [Wire; 4] = sels.limbs.clone().try_into().unwrap();
        // Identical candidate wires fold without emitting an op.
        let same = [&entries[0]; 16];
        assert_eq!(b.select16(s, &same).limbs, entries[0].limbs);
        // Constant selectors fold directly to the chosen entry without emitting an op.
        let hi = b.add_constant_64(1u64 << 63);
        let lo = b.add_constant_64(0x7fff_ffff_ffff_ffff);
        assert_eq!(b.select16([hi, lo, hi, lo], &refs).limbs, entries[5].limbs);
        assert_eq!(b.select16([lo, hi, lo, hi], &refs).limbs, entries[10].limbs);
        // Repeated identical select16 ops share their output wires; changing a selector emits a new op.
        let first = b.select16(s, &refs);
        let second = b.select16(s, &refs);
        assert_eq!(first.limbs, second.limbs);
        let other = b.select16([s[1], s[0], s[2], s[3]], &refs);
        assert_ne!(first.limbs, other.limbs);
        let trace = b.build();
        let count = trace.ops.iter().filter(|op| op.kind == OpKind::Select16).count();
        assert_eq!(count, 2);
    }
}

// Test telemetry scopes allocation tracking to interning or arithmetic oracle calls.
// Requested allocation bytes exclude allocator metadata and retained free pages.
#[cfg(test)]
pub(crate) mod cache_allocation {
    use std::alloc::{GlobalAlloc, Layout};
    use std::cell::Cell;

    #[derive(Clone, Copy, Default)]
    pub(crate) struct Counters {
        pub live: usize,
        pub peak: usize,
        pub total: usize,
        pub calls: usize,
    }
    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
        static COUNTERS: Cell<Counters> = const { Cell::new(Counters { live: 0, peak: 0, total: 0, calls: 0 }) };
    }
    impl Counters {
        pub fn begin(self) {
            COUNTERS.with(|c| c.set(self));
            ACTIVE.with(|a| {
                assert!(!a.replace(true));
            });
        }
        pub fn end() -> Self {
            ACTIVE.with(|a| a.set(false));
            COUNTERS.with(Cell::get)
        }
    }
    fn record(allocated: usize, freed: usize) {
        if ACTIVE.try_with(Cell::get).unwrap_or(false) {
            COUNTERS.with(|cell| {
                let mut c = cell.get();
                c.live += allocated;
                c.peak = c.peak.max(c.live);
                c.live = c.live.saturating_sub(freed);
                c.total += allocated;
                c.calls += usize::from(allocated != 0);
                cell.set(c);
            });
        }
    }
    struct Allocator;
    #[global_allocator]
    static ALLOCATOR: Allocator = Allocator;
    unsafe impl GlobalAlloc for Allocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let p = unsafe { mimalloc::MiMalloc.alloc(layout) };
            if !p.is_null() {
                record(layout.size(), 0);
            }
            p
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let p = unsafe { mimalloc::MiMalloc.alloc_zeroed(layout) };
            if !p.is_null() {
                record(layout.size(), 0);
            }
            p
        }
        unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
            record(0, layout.size());
            unsafe { mimalloc::MiMalloc.dealloc(p, layout) };
        }
        unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            let out = unsafe { mimalloc::MiMalloc.realloc(p, layout, size) };
            if !out.is_null() {
                record(size, layout.size());
            }
            out
        }
    }
}
