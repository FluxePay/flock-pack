use flock_field::F128;
use flock_pq_agg::coupling::{
    BATCH_SIZE, DUMMY_NOOP_PUB, H_LAT_BYTES, PROTOCOL_VERSION, PublicInputs, SLOT_K_ACTIVE,
    SlotInput, WORDS_PER_SLOT, compute_fs_hash, derive_fs_challenge, derive_link_points,
    eval_multilinear_w, eval_multilinear_w_factored, fs_preimage, make_synthetic_slots,
    pack_ternary_trits,
};
use flock_pq_agg::tables::{
    FP64_MODULUS, Fp64Ext2FoldTable, Fp64ModAddSubTable, Fp64PseudoMersenneMulTable,
    Fp64SlotDotTable, Fp64TailDotTable, GateProgram, KeccakF1600Table, Pack4x29Table, Plane,
    ProgramTape, SlotPack62Table, TernaryFsDeriveTable, WeightCrtTable, Word64XorTable,
    fill_z_dense_from_program, fp64_add, fp64_canonical, fp64_mul, fp64_sub, keccak_f1600_native,
};

fn print_table_stats(name: &str, useful_bits: usize, k: usize, prog: &GateProgram) {
    let words_per_row = k / 128;
    let tape_kind = match &prog.tape {
        ProgramTape::Compact { gates, sources } => {
            format!("Compact(gates={}, sources={})", gates.len(), sources.len())
        }
        ProgramTape::Wide { gates, sources } => {
            format!("Wide(gates={}, sources={})", gates.len(), sources.len())
        }
    };
    println!(
        "[table] {name:<24} useful_bits={useful_bits:<6} k={k:<6} words/row={words_per_row:<4} num_regs={:<6} {tape_kind}",
        prog.num_regs
    );
}

#[test]
fn test_fp64_pseudo_mersenne_mul_soundness_and_stats() {
    let tbl = Fp64PseudoMersenneMulTable::new();
    print_table_stats(
        "Fp64PseudoMersenneMul",
        tbl.table.r1cs.useful_bits,
        tbl.table.r1cs.k(),
        &tbl.program,
    );

    let cases = [
        (0u64, 0u64),
        (1u64, 1u64),
        (FP64_MODULUS - 1, FP64_MODULUS - 1),
        (FP64_MODULUS - 2, 59u64),
        (0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210),
        ((1u64 << 63) + 12345, (1u64 << 62) - 7),
    ];

    for &(a, b) in &cases {
        let z = tbl.witness(a, b, None, None);
        assert!(tbl.table.satisfies(&z), "valid witness rejected for ({a}, {b})");
        let c_off = Fp64PseudoMersenneMulTable::OUTPUT_WORD * 128;
        let got_c: u64 = (0..64)
            .filter(|&i| z[c_off + i])
            .fold(0u64, |acc, i| acc | (1u64 << i));
        assert_eq!(got_c, fp64_mul(fp64_canonical(a), fp64_canonical(b)));
    }

    // Malicious witnesses: (q', c') = (q - 1, c + p) satisfies a*b = q'p + c' over the
    // integers but c' >= p must be rejected (canonical remainder).
    {
        // Construct (a, b) with a*b = c (mod p) for a chosen small c < 59 via b = c * a^{-1}.
        let fp_pow = |mut base: u64, mut e: u64| {
            let mut acc = 1u64;
            while e > 0 {
                if e & 1 == 1 {
                    acc = fp64_mul(acc, base);
                }
                base = fp64_mul(base, base);
                e >>= 1;
            }
            acc
        };
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for t in 0..8u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let a = fp64_canonical(s) | 2;
            let c_target = 1 + (t * 7) % 58;
            let b = fp64_mul(c_target, fp_pow(a, FP64_MODULUS - 2));
            let (q, c) = Fp64PseudoMersenneMulTable::advice(a, b);
            assert_eq!(c, c_target);
            assert!(q > 0);
            let forged = tbl.witness(a, b, Some(c + FP64_MODULUS), Some(q - 1));
            assert!(!tbl.table.satisfies(&forged), "c' = c + p forgery accepted");
            // (q + 1, c - p mod 2^64) wraps: must be rejected too.
            let forged2 = tbl.witness(a, b, Some(c.wrapping_sub(FP64_MODULUS)), Some(q + 1));
            assert!(!tbl.table.satisfies(&forged2), "wrapped remainder forgery accepted");
        }
        // Random wrong (q, c) pairs over many inputs must all be rejected.
        for t in 0..64u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let a = fp64_canonical(s);
            let b = fp64_canonical(s ^ (t << 17));
            let (q, c) = Fp64PseudoMersenneMulTable::advice(a, b);
            let bad_q = tbl.witness(a, b, Some(c), Some(q ^ (1 << (t % 64))));
            assert!(!tbl.table.satisfies(&bad_q), "bad quotient accepted");
            let bad_c = tbl.witness(a, b, Some(c ^ (1 << (t % 64))), Some(q));
            assert!(!tbl.table.satisfies(&bad_c), "bad remainder accepted");
        }
    }

    // Reject wrong output c
    let (_, c_ok) = Fp64PseudoMersenneMulTable::advice(12345, 67890);
    let bad_c = tbl.witness(12345, 67890, Some(c_ok ^ 1), None);
    assert!(!tbl.table.satisfies(&bad_c), "bad c accepted");

    // Reject non-canonical c >= p (even if c === a*b mod p! e.g. a=0, b=0, c=p, q=... won't match)
    let bad_noncanon_c = tbl.witness(0, 0, Some(FP64_MODULUS), None);
    assert!(
        !tbl.table.satisfies(&bad_noncanon_c),
        "non-canonical c = p accepted"
    );

    // Reject non-canonical c = p with matching quotient q = p - 1? (Wait: 0*0 + 59q = 2^64 q + p -> -q*(2^64-59) = p -> no q in [0,p),
    // try a*b = p - 1 with forged (q, c): try a = FP64_MODULUS (non-canonical input!))
    let bad_noncanon_a = tbl.witness(FP64_MODULUS, 1, Some(0), Some(1));
    assert!(
        !tbl.table.satisfies(&bad_noncanon_a),
        "non-canonical input a = p accepted"
    );

    // Reject invalid carry_out_128 != 0 forgery: e.g. huge q such that a*b + 59*q wraps 128 bits
    // If q = u64::MAX, a = 2^64-60, b = 2^64-60: 2^64 q + c overflows 128 bits on LHS+RHS mismatch or wrap
    let a_max = FP64_MODULUS - 1;
    let (_, c_max) = Fp64PseudoMersenneMulTable::advice(a_max, a_max);
    let bad_overflow = tbl.witness(a_max, a_max, Some(c_max), Some(u64::MAX));
    assert!(
        !tbl.table.satisfies(&bad_overflow),
        "non-canonical q / 128-bit overflow accepted"
    );

    // Verify GateProgram SIMD packing produces bit-identical R1CS witness words as BooleanTable::fill
    let real_used_words = tbl.table.r1cs.useful_bits.div_ceil(128);
    let mut input_rows = vec![[0u64; 4]; cases.len()];
    for (r, &(a, b)) in cases.iter().enumerate() {
        let (q, c) = Fp64PseudoMersenneMulTable::advice(a, b);
        input_rows[r] = [a, b, c, q];
    }
    let mut q_slot = vec![F128::ZERO; cases.len() * real_used_words];
    fill_z_dense_from_program(
        &tbl.program,
        tbl.table.gates.len(),
        real_used_words,
        cases.len(),
        &mut q_slot,
        |start_row, live, regs: &mut [Plane]| {
            let one_reg = tbl.program.input_regs[tbl.table.one] as usize;
            regs[one_reg] = Plane([u64::MAX; 4]);
            let word_gates = [0usize, 128, 256, Fp64PseudoMersenneMulTable::QUOTIENT_BIT];
            for r_off in 0..live {
                let lane = r_off / 64;
                let bp = r_off % 64;
                let vals = &input_rows[start_row + r_off];
                for (w_idx, &g0) in word_gates.iter().enumerate() {
                    let v = vals[w_idx];
                    for bit in 0..64 {
                        if (v >> bit) & 1 != 0 {
                            let reg = tbl.program.input_regs[g0 + bit] as usize;
                            regs[reg][lane] |= 1u64 << bp;
                        }
                    }
                }
            }
        },
    );
    for (r, &(a, b)) in cases.iter().enumerate() {
        let z_ref = tbl.witness(a, b, None, None);
        for w in 0..real_used_words {
            let mut exp_lo = 0u64;
            let mut exp_hi = 0u64;
            for bit in 0..64 {
                if z_ref[w * 128 + bit] {
                    exp_lo |= 1u64 << bit;
                }
                if z_ref[w * 128 + 64 + bit] {
                    exp_hi |= 1u64 << bit;
                }
            }
            assert_eq!(
                q_slot[w * cases.len() + r],
                F128::new(exp_lo, exp_hi),
                "GateProgram mismatch at row {r} word {w}"
            );
        }
    }
}

#[test]
fn test_fp64_mod_add_sub_soundness_and_stats() {
    let tbl = Fp64ModAddSubTable::new();
    print_table_stats(
        "Fp64ModAddSub",
        tbl.table.r1cs.useful_bits,
        tbl.table.r1cs.k(),
        &tbl.program,
    );

    let pairs = [
        (0u64, 0u64, false),
        (0u64, 1u64, true),
        (FP64_MODULUS - 1, FP64_MODULUS - 1, false),
        (FP64_MODULUS - 1, FP64_MODULUS - 1, true),
        (100u64, 200u64, true),
        (0xabcd_ef01_2345_6789, 0x9876_5432_10fe_dcba, false),
    ];

    for &(a, b, is_sub) in &pairs {
        let z = tbl.witness(a, b, is_sub, None);
        assert!(tbl.table.satisfies(&z));
        let c_off = Fp64ModAddSubTable::OUTPUT_WORD * 128;
        let got_c: u64 = (0..64)
            .filter(|&i| z[c_off + i])
            .fold(0u64, |acc, i| acc | (1u64 << i));
        let expected = if is_sub {
            fp64_sub(a, b)
        } else {
            fp64_add(a, b)
        };
        assert_eq!(got_c, expected);
    }

    // Reject wrong output or non-canonical input/output
    let bad_sum = tbl.witness(5, 7, false, Some(13));
    assert!(!tbl.table.satisfies(&bad_sum));
    let bad_noncanon = tbl.witness(FP64_MODULUS - 1, 1, false, Some(FP64_MODULUS));
    assert!(!tbl.table.satisfies(&bad_noncanon));
    let bad_a = tbl.witness(FP64_MODULUS, 0, false, Some(0));
    assert!(!tbl.table.satisfies(&bad_a));

    // Malicious quotient/remainder: (p-1) + 2 = p + 1 => honest (q=1, c=1); the forged
    // (q=0, c=p+1) satisfies the integer equation but c >= p must be rejected.
    let honest = tbl.witness_with_q(FP64_MODULUS - 1, 2, false, Some(1), true);
    assert!(tbl.table.satisfies(&honest));
    let forged = tbl.witness_with_q(FP64_MODULUS - 1, 2, false, Some(FP64_MODULUS + 1), false);
    assert!(!tbl.table.satisfies(&forged), "non-canonical c = p + 1 (q = 0) accepted");
    // Sub: 0 - (p - 1) = 1 (q = 1); forged (q = 0, c = 1 - (p-1) mod 2^64) must be rejected.
    let honest_sub = tbl.witness_with_q(0, FP64_MODULUS - 1, true, Some(1), true);
    assert!(tbl.table.satisfies(&honest_sub));
    let forged_sub = tbl.witness_with_q(
        0,
        FP64_MODULUS - 1,
        true,
        Some(1u64.wrapping_sub(FP64_MODULUS - 1)),
        false,
    );
    assert!(!tbl.table.satisfies(&forged_sub), "wrapped sub forgery accepted");
    // Flip every single bit of c / q on random inputs: all must be rejected.
    let mut s = 0x1234_5678_9abc_def1u64;
    for t in 0..128u64 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let a = fp64_canonical(s);
        let bv = fp64_canonical(s.rotate_left(31));
        let is_sub = t & 1 == 1;
        let (q, c) = Fp64ModAddSubTable::advice(a, bv, is_sub);
        let ok = tbl.witness_with_q(a, bv, is_sub, Some(c), q != 0);
        assert!(tbl.table.satisfies(&ok));
        let bad_c = tbl.witness_with_q(a, bv, is_sub, Some(c ^ (1 << (t % 64))), q != 0);
        assert!(!tbl.table.satisfies(&bad_c), "bad add/sub remainder accepted");
        let bad_q = tbl.witness_with_q(a, bv, is_sub, Some(c), q == 0);
        assert!(!tbl.table.satisfies(&bad_q), "bad add/sub quotient accepted");
    }
}

#[test]
fn test_fp64_slot_dot_soundness_and_stats() {
    let wcrt = WeightCrtTable::new();
    print_table_stats(
        "WeightCrt",
        wcrt.table.r1cs.useful_bits,
        wcrt.table.r1cs.k(),
        &wcrt.program,
    );
    let pack29 = Pack4x29Table::new();
    print_table_stats(
        "Pack4x29",
        pack29.table.r1cs.useful_bits,
        pack29.table.r1cs.k(),
        &pack29.program,
    );
    let tbl = Fp64SlotDotTable::new();
    print_table_stats(
        "Fp64SlotDot",
        tbl.table.r1cs.useful_bits,
        tbl.table.r1cs.k(),
        &tbl.program,
    );

    let mut w = [0u64; Fp64SlotDotTable::M_WORDS];
    let mut w1 = [[0u64; 2]; Fp64SlotDotTable::M_WORDS];
    let mut w2 = [[0u64; 2]; Fp64SlotDotTable::M_WORDS];
    let acc_in = [
        [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64],
        [0x9999_aaaa_bbbb_ccccu64, 0xdddd_eeee_ffff_0001u64],
    ];
    for k in 0..Fp64SlotDotTable::M_WORDS {
        w[k] = ((1u64 << 62) - 1) ^ ((k as u64) * 0x1234_5678_9ab);
        w[k] &= (1u64 << 62) - 1;
        w1[k] = [
            fp64_canonical(0xffff_ffff_ffff_ff00u64.wrapping_sub(k as u64)),
            fp64_canonical(0x0123_4567_89ab_cdefu64.wrapping_add(k as u64 * 17)),
        ];
        w2[k] = [
            fp64_canonical(0xfedc_ba98_7654_3210u64.wrapping_add(k as u64 * 31)),
            fp64_canonical(0xffff_ffff_ffff_ffbfu64),
        ];
    }

    let z = tbl.witness(&wcrt, &w, &w1, &w2, &acc_in, None);
    if !tbl.table.satisfies(&z) {
        for g in 0..tbl.table.gates.len() {
            let av = flock_pq_agg::tables::BooleanTable::eval(&tbl.table.r1cs.a_0.rows[g], &z);
            let bv = flock_pq_agg::tables::BooleanTable::eval(&tbl.table.r1cs.b_0.rows[g], &z);
            if (av & bv) != z[g] {
                panic!(
                    "Fp64SlotDot failed at gate {g}/{}: gate={:?} av={av} bv={bv} z[g]={}",
                    tbl.table.gates.len(),
                    tbl.table.gates[g],
                    z[g]
                );
            }
        }
        panic!("Fp64SlotDot witness failed R1CS!");
    }

    // Check against native exact arithmetic mod p
    let mut exp1 = acc_in[0];
    let mut exp2 = acc_in[1];
    for k in 0..Fp64SlotDotTable::M_WORDS {
        let wk = fp64_canonical(w[k]);
        exp1[0] = fp64_add(exp1[0], fp64_mul(wk, w1[k][0]));
        exp1[1] = fp64_add(exp1[1], fp64_mul(wk, w1[k][1]));
        exp2[0] = fp64_add(exp2[0], fp64_mul(wk, w2[k][0]));
        exp2[1] = fp64_add(exp2[1], fp64_mul(wk, w2[k][1]));
    }
    let read_ext2 = |word_idx: usize| -> [u64; 2] {
        let b = word_idx * 128;
        let c0 = (0..64).filter(|&i| z[b + i]).fold(0u64, |acc, i| acc | (1u64 << i));
        let c1 = (0..64).filter(|&i| z[b + 64 + i]).fold(0u64, |acc, i| acc | (1u64 << i));
        [c0, c1]
    };
    assert_eq!(read_ext2(Fp64SlotDotTable::ACC_OUT_START), exp1);
    assert_eq!(read_ext2(Fp64SlotDotTable::ACC_OUT_START + 1), exp2);

    // Fault injection: tamper acc_out
    let mut bad_acc = [exp1, exp2];
    bad_acc[0][0] ^= 1;
    let z_bad = tbl.witness(&wcrt, &w, &w1, &w2, &acc_in, Some(bad_acc));
    assert!(!tbl.table.satisfies(&z_bad), "tampered acc_out accepted");
}

#[test]
fn test_fp64_tail_dot_and_ext2_fold_soundness_and_stats() {
    let tail_tbl = Fp64TailDotTable::new();
    print_table_stats(
        "Fp64TailDot",
        tail_tbl.table.r1cs.useful_bits,
        tail_tbl.table.r1cs.k(),
        &tail_tbl.program,
    );
    let fold_tbl = Fp64Ext2FoldTable::new();
    print_table_stats(
        "Fp64Ext2Fold",
        fold_tbl.table.r1cs.useful_bits,
        fold_tbl.table.r1cs.k(),
        &fold_tbl.program,
    );

    let w_vals = [1023u64, (1u64 << 42) - 7, 3u64, 15u64, 255u64];
    let w1 = [
        [FP64_MODULUS - 1, FP64_MODULUS - 2],
        [12345, 67890],
        [0xaaaa_bbbb_cccc_dddd, 0x1111_2222_3333_4444],
        [0, FP64_MODULUS - 1],
        [999, 888],
    ];
    let w2 = [
        [FP64_MODULUS - 1, 7],
        [42, FP64_MODULUS - 5],
        [1, 2],
        [3, 4],
        [5, 6],
    ];
    let acc_in = [[FP64_MODULUS - 3, 19], [FP64_MODULUS - 1, 0]];
    let z_tail = tail_tbl.witness(w_vals, &w1, &w2, &acc_in, None);
    assert!(tail_tbl.table.satisfies(&z_tail), "Fp64TailDot rejected valid witness");
    let mut exp1 = acc_in[0];
    let mut exp2 = acc_in[1];
    for t in 0..5 {
        exp1[0] = fp64_add(exp1[0], fp64_mul(w_vals[t], w1[t][0]));
        exp1[1] = fp64_add(exp1[1], fp64_mul(w_vals[t], w1[t][1]));
        exp2[0] = fp64_add(exp2[0], fp64_mul(w_vals[t], w2[t][0]));
        exp2[1] = fp64_add(exp2[1], fp64_mul(w_vals[t], w2[t][1]));
    }
    let read_word_pair = |z: &[bool], w_idx: usize| -> [u64; 2] {
        let b = w_idx * 128;
        let c0 = (0..64).filter(|&i| z[b + i]).fold(0u64, |acc, i| acc | (1u64 << i));
        let c1 = (0..64).filter(|&i| z[b + 64 + i]).fold(0u64, |acc, i| acc | (1u64 << i));
        [c0, c1]
    };
    assert_eq!(read_word_pair(&z_tail, Fp64TailDotTable::ACC_OUT_START), exp1);
    assert_eq!(read_word_pair(&z_tail, Fp64TailDotTable::ACC_OUT_START + 1), exp2);
    let z_tail_bad = tail_tbl.witness(w_vals, &w1, &w2, &acc_in, Some(1));
    assert!(!tail_tbl.table.satisfies(&z_tail_bad), "Fp64TailDot accepted bad quotient");

    // Fp64Ext2Fold edge cases: b < a, b == a, maximal inputs p - 1
    let fold_cases = [
        ([0, 0], [0, 0], [0, 0]),
        ([FP64_MODULUS - 1, 5], [3, FP64_MODULUS - 1], [FP64_MODULUS - 1, FP64_MODULUS - 1]),
        ([0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210], [7, 11], [FP64_MODULUS - 2, 19]),
    ];
    for &(a, b, r) in &fold_cases {
        let zf = fold_tbl.witness(a, b, r, None);
        assert!(fold_tbl.table.satisfies(&zf), "Fp64Ext2Fold rejected valid witness");
        let got = read_word_pair(&zf, 3);
        let d0 = fp64_sub(b[0], a[0]);
        let d1 = fp64_sub(b[1], a[1]);
        let p0 = fp64_mul(r[0], d0);
        let p1 = fp64_mul(r[1], d1);
        let c0 = fp64_add(a[0], fp64_add(p0, fp64_add(p1, p1)));
        let c1 = fp64_add(a[1], fp64_add(fp64_mul(r[0], d1), fp64_mul(r[1], d0)));
        assert_eq!(got, [c0, c1], "Fp64Ext2Fold output mismatch");
    }
    let bad_fold = fold_tbl.witness([10, 20], [5, 30], [7, 9], Some([0, 0]));
    assert!(!fold_tbl.table.satisfies(&bad_fold), "Fp64Ext2Fold accepted tampered out");
    let noncanon_fold = fold_tbl.witness([FP64_MODULUS, 0], [0, 0], [0, 0], None);
    assert!(!fold_tbl.table.satisfies(&noncanon_fold), "Fp64Ext2Fold accepted non-canonical a >= p");
}

#[test]
fn test_keccak_f1600_soundness_and_stats() {
    let tbl = KeccakF1600Table::new();
    print_table_stats(
        "KeccakF1600",
        tbl.table.r1cs.useful_bits,
        tbl.table.r1cs.k(),
        &tbl.program,
    );

    let mut state = [0u64; 25];
    for i in 0..25 {
        state[i] = 0x0123_4567_89ab_cdefu64.wrapping_mul((i + 1) as u64);
    }
    let z = tbl.witness(&state, None);
    assert!(tbl.table.satisfies(&z), "KeccakF1600 valid witness rejected");

    let mut expected = state;
    keccak_f1600_native(&mut expected);
    for (i, &exp) in expected.iter().enumerate() {
        let base = (tbl.out_word_start + i / 2) * 128 + (i % 2) * 64;
        let got = (0..64).filter(|&b| z[base + b]).fold(0u64, |a, b| a | (1u64 << b));
        assert_eq!(got, exp, "KeccakF1600 output lane {i} mismatch");
    }

    // Tampered output must fail
    let mut bad = expected;
    bad[13] ^= 1 << 42;
    let z_bad = tbl.witness(&state, Some(&bad));
    assert!(!tbl.table.satisfies(&z_bad), "KeccakF1600 tampered output accepted");
}

#[test]
fn test_ternary_fs_derive_and_slot_pack62_and_word64_xor() {
    let tern = TernaryFsDeriveTable::new();
    print_table_stats(
        "TernaryFsDerive",
        tern.table.r1cs.useful_bits,
        tern.table.r1cs.k(),
        &tern.program,
    );
    let pack = SlotPack62Table::new();
    print_table_stats(
        "SlotPack62",
        pack.table.r1cs.useful_bits,
        pack.table.r1cs.k(),
        &pack.program,
    );
    let xor_tbl = Word64XorTable::new();
    print_table_stats(
        "Word64Xor",
        xor_tbl.table.r1cs.useful_bits,
        xor_tbl.table.r1cs.k(),
        &xor_tbl.program,
    );

    // Build real slot using coupling.rs
    let slots = make_synthetic_slots(2, 0x9999_1111);
    let slot = &slots[0];
    let h_fs = compute_fs_hash(&slot.pub_inputs, &slot.h_lat);
    let mut xof_bytes = [0u8; 100];
    let mut xof_h = blake3::Hasher::new();
    xof_h.update(b"FLUXE-PQ-CHAL-V1");
    xof_h.update(&h_fs);
    xof_h.finalize_xof().fill(&mut xof_bytes);

    let z_tern = tern.witness(&xof_bytes, None);
    assert!(tern.table.satisfies(&z_tern));
    let expected_c = pack_ternary_trits(&slot.c_trits).unwrap();
    let c0_expected = TernaryFsDeriveTable::pack_trits_62(&slot.c_trits);
    let z_tern_bad = tern.witness(
        &xof_bytes,
        Some([c0_expected[0] ^ 1, c0_expected[1], c0_expected[2]]),
    );
    assert!(!tern.table.satisfies(&z_tern_bad));
    let _ = expected_c;

    // Test SlotPack62Table witness against SlotInput::pack_words()
    let words = slot.pack_words().unwrap();
    let preimage = fs_preimage(&slot.pub_inputs, &slot.h_lat);
    let mut z_pack = vec![false; pack.table.r1cs.k()];
    // Input msg_bytes (438 B) into words 0..28
    for (byte_idx, &byte) in preimage.iter().enumerate() {
        let word = byte_idx / 16;
        let off = (byte_idx % 16) * 8;
        for bit in 0..8 {
            z_pack[word * 128 + off + bit] = (byte >> bit) & 1 != 0;
        }
    }
    // Header word 28
    for bit in 0..10 {
        z_pack[SlotPack62Table::HEADER_WORD * 128 + bit] = (words[0] >> bit) & 1 != 0;
    }
    // Chal words 29..31
    for bit in 0..62 {
        z_pack[SlotPack62Table::CHAL_WORD_START * 128 + bit] = (words[57] >> bit) & 1 != 0;
        z_pack[SlotPack62Table::CHAL_WORD_START * 128 + 64 + bit] = (words[58] >> bit) & 1 != 0;
    }
    for bit in 0..4 {
        z_pack[(SlotPack62Table::CHAL_WORD_START + 1) * 128 + bit] = (words[59] >> bit) & 1 != 0;
    }
    // z_digest words 31..33
    for (byte_idx, &byte) in slot.z_digest.iter().enumerate() {
        let word = SlotPack62Table::ZDIGEST_WORD_START + byte_idx / 16;
        let off = (byte_idx % 16) * 8;
        for bit in 0..8 {
            z_pack[word * 128 + off + bit] = (byte >> bit) & 1 != 0;
        }
    }
    pack.table.fill(&mut z_pack);
    assert!(pack.table.satisfies(&z_pack), "SlotPack62 failed R1CS!");

    // Check output full words & tail word match SlotInput::pack_words()!
    for (pos_full, &w_idx) in SlotPack62Table::FULL_WORD_INDICES.iter().enumerate() {
        let chunk = pos_full / 30;
        let in_chunk = pos_full % 30;
        let word = SlotPack62Table::OUT_WORD_START + chunk * 15 + in_chunk / 2;
        let off = (in_chunk % 2) * 64;
        let got = (0..62)
            .filter(|&b| z_pack[word * 128 + off + b])
            .fold(0u64, |a, b| a | (1u64 << b));
        assert_eq!(got, words[w_idx], "SlotPack62 W[{w_idx}] mismatch");
    }
    let tail_word = SlotPack62Table::OUT_WORD_START + 30;
    for (t, &w_idx) in Fp64TailDotTable::TAIL_INDICES.iter().enumerate() {
        let off = Fp64TailDotTable::TAIL_OFFS[t];
        let nbits = Fp64TailDotTable::TAIL_BITS[t];
        let got = (0..nbits)
            .filter(|&b| z_pack[tail_word * 128 + off + b])
            .fold(0u64, |a, b| a | (1u64 << b));
        assert_eq!(got, words[w_idx], "SlotPack62 tail W[{w_idx}] mismatch");
    }

    // Tampered non-canonical h_lat must fail SlotPack62!
    let mut bad_preimage = preimage;
    let noncanon = FP64_MODULUS.to_le_bytes();
    bad_preimage[182..190].copy_from_slice(&noncanon);
    let mut z_pack_bad = vec![false; pack.table.r1cs.k()];
    for (byte_idx, &byte) in bad_preimage.iter().enumerate() {
        let word = byte_idx / 16;
        let off = (byte_idx % 16) * 8;
        for bit in 0..8 {
            z_pack_bad[word * 128 + off + bit] = (byte >> bit) & 1 != 0;
        }
    }
    for bit in 0..10 {
        z_pack_bad[SlotPack62Table::HEADER_WORD * 128 + bit] = (words[0] >> bit) & 1 != 0;
    }
    pack.table.fill(&mut z_pack_bad);
    assert!(
        !pack.table.satisfies(&z_pack_bad),
        "non-canonical h_lat coeff accepted by SlotPack62"
    );

    // Word64Xor
    let mut z_xor = vec![false; xor_tbl.table.r1cs.k()];
    let x0 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
    let x1 = 0xaaaa_5555_1234_5678_9abc_def0_0f0f_f0f0u128;
    let x2 = x0 ^ x1;
    for b in 0..128 {
        z_xor[b] = (x0 >> b) & 1 != 0;
        z_xor[128 + b] = (x1 >> b) & 1 != 0;
        z_xor[256 + b] = (x2 >> b) & 1 != 0;
    }
    xor_tbl.table.fill(&mut z_xor);
    assert!(xor_tbl.table.satisfies(&z_xor));
    z_xor[256] = !z_xor[256];
    assert!(!xor_tbl.table.satisfies(&z_xor));
}

#[test]
fn test_coupling_matches_golden_fixtures() {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../golden_fixtures");

    let fs_txt = std::fs::read_to_string(base.join("fs_transcript_v1.json")).unwrap();
    let fs_v: serde_json::Value = serde_json::from_str(&fs_txt).unwrap();
    let vec0 = &fs_v["vectors"][0];
    assert_eq!(
        hex_encode(&DUMMY_NOOP_PUB.to_bytes()),
        fs_v["dummy_noop_pub"]["canonical_bytes_hex"]
            .as_str()
            .unwrap()
    );
    let h_lat_hex = vec0["h_lat_hex"].as_str().unwrap();
    let h_lat_vec = hex_decode(h_lat_hex);
    let h_lat: [u8; H_LAT_BYTES] = h_lat_vec.try_into().unwrap();
    let (h_fs, c_trits) = derive_fs_challenge(&DUMMY_NOOP_PUB, &h_lat);
    assert_eq!(hex_encode(&h_fs), vec0["h_fs_hex"].as_str().unwrap());
    assert_eq!(
        hex_encode(&pack_ternary_trits(&c_trits).unwrap()),
        vec0["c_packed_hex"].as_str().unwrap()
    );

    let coup_txt = std::fs::read_to_string(base.join("coupling_layout_v1.json")).unwrap();
    let coup_v: serde_json::Value = serde_json::from_str(&coup_txt).unwrap();
    assert_eq!(coup_v["batch_size"].as_u64().unwrap() as usize, BATCH_SIZE);
    assert_eq!(coup_v["k_active"].as_u64().unwrap() as usize, SLOT_K_ACTIVE);

    let seed = hex_decode(coup_v["transcript_seed_hex"].as_str().unwrap());
    let (z1, z2) = derive_link_points(&seed);
    let slots: Vec<[u64; WORDS_PER_SLOT]> = coup_v["synthetic_slots_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|arr| {
            let mut w = [0u64; WORDS_PER_SLOT];
            for (i, v) in arr.as_array().unwrap().iter().enumerate() {
                w[i] = v.as_u64().unwrap();
            }
            w
        })
        .collect();
    let y1 = eval_multilinear_w_factored(&slots, &z1[0..7].try_into().unwrap(), &z1[7..10]);
    let y2 = eval_multilinear_w_factored(&slots, &z2[0..7].try_into().unwrap(), &z2[7..10]);
    assert_eq!(y1.c0, coup_v["synthetic_y1"][0].as_u64().unwrap());
    assert_eq!(y1.c1, coup_v["synthetic_y1"][1].as_u64().unwrap());
    assert_eq!(y2.c0, coup_v["synthetic_y2"][0].as_u64().unwrap());
    assert_eq!(y2.c1, coup_v["synthetic_y2"][1].as_u64().unwrap());

    let dense: Vec<u64> = slots.iter().flat_map(|s| s.iter().copied()).collect();
    assert_eq!(eval_multilinear_w(&dense, &z1[0..10]), y1);
    assert_eq!(eval_multilinear_w(&dense, &z2[0..10]), y2);

    // Also verify SlotInput::pack_words/unpack_words roundtrip
    let synth = make_synthetic_slots(4, 123456);
    for s in &synth {
        let w = s.pack_words().unwrap();
        let u = SlotInput::unpack_words(&w).unwrap();
        assert_eq!(&u, s);
        let pub_round = PublicInputs::from_bytes(&u.pub_inputs.to_bytes()).unwrap();
        assert_eq!(pub_round, s.pub_inputs);
        assert_eq!(s.version, PROTOCOL_VERSION);
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_decode(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn test_word64_check_and_golomb_step_tables() {
    use flock_pq_agg::tables::{GolombStepTable, Word64CheckTable};

    let checker = Word64CheckTable::new();
    let golomb = GolombStepTable::new();
    print_table_stats(
        "Word64Check",
        checker.table.r1cs.useful_bits,
        checker.table.r1cs.k(),
        &checker.program,
    );
    print_table_stats(
        "GolombStep",
        golomb.table.r1cs.useful_bits,
        golomb.table.r1cs.k(),
        &golomb.program,
    );
    assert!(matches!(checker.program.tape, ProgramTape::Compact { .. }));
    assert!(matches!(golomb.program.tape, ProgramTape::Compact { .. }));
    assert!(checker.table.r1cs.k() / 128 <= 8);
    assert!(golomb.table.r1cs.k() / 128 <= 32);

    // 1. Word64Check soundness: mask check, < p check, <= mask check, plus corrupted outputs
    let val = FP64_MODULUS - 1;
    let mask = 0u64;
    let flags = 1 | 2; // masked zero (with mask=0) AND < p
    let (canon, is_canon) = Word64CheckTable::advice(val);
    assert_eq!((canon, is_canon), (val, 1));
    let mut row = checker.witness(val, mask, flags);
    assert!(checker.table.satisfies(&row));
    // Corrupt mask check
    let bad = checker.witness(val | 1, 1, 1);
    assert!(!checker.table.satisfies(&bad));
    // Non-canonical p should yield is_canon = 0 (and fail flags=2)
    let (c_p, ic_p) = Word64CheckTable::advice(FP64_MODULUS);
    assert_eq!((c_p, ic_p), (0, 0));
    assert!(!checker.table.satisfies(&checker.witness(FP64_MODULUS, mask, 2)));
    // With flags=0, FP64_MODULUS -> (0, 0) passes
    row = checker.witness(FP64_MODULUS, mask, 0);
    assert!(checker.table.satisfies(&row));
    // Corrupt canon output bit in witness (bits 256..320)
    let mut bad_canon = row.clone();
    bad_canon[256] = !bad_canon[256];
    assert!(!checker.table.satisfies(&bad_canon));
    // Max-bound check (flags=4): val <= mask
    assert!(checker.table.satisfies(&checker.witness(123, 200, 4)));
    assert!(!checker.table.satisfies(&checker.witness(201, 200, 4)));

    // 2. GolombStep soundness across real Golomb-Rice zig-zag encoding (unary 1s + 0 stop bit + 8-bit rem)
    let grow0 = golomb.witness(0xAAAA, 0xBBBB, 0, 0, false, 777);
    assert!(golomb.table.satisfies(&grow0));

    let vals: Vec<i64> = vec![5, -1, -300, 0, 257];
    let mut bitstream = 0u128;
    let mut total_bits = 0u32;
    for &x in &vals {
        let zz = if x >= 0 { (x as u64) * 2 } else { ((-x) as u64) * 2 - 1 };
        let q = zz >> 8;
        let r = zz & 0xFF;
        // unary q ones then 0 stop bit
        for _ in 0..q {
            bitstream |= 1u128 << total_bits;
            total_bits += 1;
        }
        total_bits += 1; // 0 stop bit
        bitstream |= (r as u128) << total_bits;
        total_bits += 8;
    }
    let w0 = bitstream as u64;
    let w1 = (bitstream >> 64) as u64;
    let mut bit_pos = 0u32;
    let mut q_acc = 0u8;
    let mut l2 = 0u64;
    let mut step = 0usize;
    let mut decoded = Vec::new();
    while bit_pos < total_bits {
        let cur_w0 = if bit_pos < 64 { w0 } else { w1 };
        let cur_w1 = if bit_pos < 64 { w1 } else { 0 };
        let cur_bp = (bit_pos & 63) as u8;
        let (z_fp, l2_next, st_out) =
            GolombStepTable::advice(cur_w0, cur_w1, cur_bp, q_acc, true, l2);
        let grow = golomb.witness(cur_w0, cur_w1, cur_bp, q_acc, true, l2);
        assert!(golomb.table.satisfies(&grow), "GolombStep failed at step {step}");
        // Negative: flip output z_fp bit 0 (bit 256)
        let mut bad_grow = grow.clone();
        bad_grow[256] = !bad_grow[256];
        assert!(!golomb.table.satisfies(&bad_grow));
        let next_bp = (st_out & 63) as u32;
        let next_q = ((st_out >> 6) & 0xFF) as u8;
        let emit_flag = (st_out >> 16) & 1;
        let word_adv = (st_out >> 17) & 1;
        let step_bits = ((st_out >> 24) & 63) as u32;
        if emit_flag == 1 {
            let signed = if z_fp <= 10000 {
                z_fp as i64
            } else {
                -((FP64_MODULUS - z_fp) as i64)
            };
            decoded.push(signed);
        }
        assert_eq!(bit_pos + step_bits, (bit_pos & !63) + if word_adv == 1 { 64 } else { 0 } + next_bp);
        bit_pos += step_bits;
        q_acc = next_q;
        l2 = l2_next;
        step += 1;
    }
    assert_eq!(decoded, vals);
    let expected_l2: u64 = vals.iter().map(|v| (v * v) as u64).sum();
    assert_eq!(l2, expected_l2);
}

