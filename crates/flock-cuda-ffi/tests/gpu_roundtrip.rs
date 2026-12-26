//! GPU prove -> Rust verify roundtrips. Needs a Blackwell GPU (sm_120):
//!   cargo test -p flock-cuda-ffi --release --features gpu -- --ignored --nocapture
//!
//! The CUDA prover (cuda-ghash/prove_ffi.cu) returns a flat little-endian
//! stream; `gpu_prove` mirrors its FfiWriter layout exactly, rebuilds the
//! typed `R1csProofLigerito` (F256 ladder: capped Merkle commitments,
//! stratified queries, the full 128-bit grinding schedule), and runs the
//! ordinary Rust verifier. One roundtrip per proof size: m = 14 +
//! n_blocks_log, gated on a Ligerito config existing for that m.
#![cfg(feature = "gpu")]


#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::{
    ffi::{CString, c_char},
    fmt::Debug,
    fs::read,
    ptr::{null, null_mut},
    slice::from_raw_parts,
    sync::{Mutex, OnceLock},
    time::Instant,
};

use b3::build_block_r1cs;
use flock_core::merkle::HashKind;
use flock_cuda_ffi::gpu::device_count;
use flock_prover::{
    challenger::FsChallenger,
    field::{F8, F128, F256},
    lincheck::{self, LincheckProof},
    ntt::AdditiveNttGf8,
    pcs::{
        BatchOpeningProofLigerito, Commitment, PcsParams,
        ligerito::{FinalProof, LigeritoProof, RecursiveProof, SumcheckMessage256},
        ring_switch::RingSwitchProof,
    },
    proof::R1csProofLigerito,
    prover::prove_ligerito,
    r1cs::{BlockR1cs, SparseBinaryMatrix},
    r1cs_hashes::blake3 as b3,
    verifier,
    zerocheck::{K_SKIP, ZerocheckProof},
};
use lincheck::SparseMatrixCircuit;
use verifier::verify_ligerito;

const DOMAIN: &[u8] = b"flock-lig-r1cs-v0";
/// cuda-ghash hashes Merkle trees and the Fiat–Shamir transcript with
/// SHA-256 only (`merkle.cuh`, `challenger.hpp`), so every Rust twin pins
/// it instead of inheriting the repo default (BLAKE3).
const CUDA_HASH: HashKind = HashKind::Sha256;
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());
static BLAKE3_CSC_MATRICES: OnceLock<CscMatrices> = OnceLock::new();

struct CscMatrices {
    a_col_ptr: Vec<u32>,
    a_rows: Vec<u32>,
    b_col_ptr: Vec<u32>,
    b_rows: Vec<u32>,
}

#[repr(C)]
struct ProveParams {
    m: i32,
    statement_digest: *const u8,
    domain: *const u8,
    domain_len: u32,
    a_col_ptr: *const u32,
    a_rows: *const u32,
    a_nnz: u32,
    b_col_ptr: *const u32,
    b_rows: *const u32,
    b_nnz: u32,
    const_pin_col: i32,
    useful_bits: i32,
    k_log: i32,
    zc_mcol: *const u8,
    zc_f8mul: *const u8,
    initial_k: i32,
    num_levels: i32,
    log_inv_rates: *const i32,
    recursive_ks: *const i32,
    queries: *const i32,
    grinding_bits: *const i32,
    claim_batch_grinding_bits: *const i32,
    consistency_batch_grinding_bits: *const i32,
    ood_samples: *const i32,
    recursive_steps: i32,
    zc_initial_bits: i32,
    zc_skip_bits: i32,
    zc_round_bits: i32,
    lc_alpha_bits: i32,
    lc_beta_bits: i32,
    lc_round_bits: i32,
    lc_skip_bits: i32,
    rs_bits: i32,
    gamma_bits: i32,
    dump_z_path: *const c_char,
}

unsafe extern "C" {
    fn flock_cuda_prove_blake3(
        p: *const ProveParams,
        out: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn flock_cuda_free(p: *mut u8);
}

#[test]
#[ignore] // needs an sm_120 GPU; run explicitly with --ignored
fn gpu_link_smoke() {
    let n = device_count();
    assert!(n > 0, "no CUDA device visible (got {n})");
}

// `lincheck.rs::csc_from_rows` twin (same as dump_lincheck_vectors).
fn csc_from_rows(m: &SparseBinaryMatrix) -> (Vec<u32>, Vec<u32>) {
    let mut col_ptr = vec![0u32; m.num_cols + 1];
    for row in m.rows.iter() {
        for &c in row {
            col_ptr[c + 1] += 1;
        }
    }
    for c in 0..m.num_cols {
        col_ptr[c + 1] += col_ptr[c];
    }
    let mut next = col_ptr.clone();
    let mut rows_flat = vec![0u32; *col_ptr.last().unwrap() as usize];
    for (r, row) in m.rows.iter().enumerate() {
        for &c in row {
            rows_flat[next[c] as usize] = r as u32;
            next[c] += 1;
        }
    }
    (col_ptr, rows_flat)
}

// Zerocheck round-1 kernel tables (same as dump_zerocheck_full_vectors).
fn zerocheck_tables() -> (Vec<u8>, Vec<u8>) {
    let ntt_s = AdditiveNttGf8::new(K_SKIP, F8::ZERO);
    let ntt_l = AdditiveNttGf8::new(K_SKIP, F8(1u8 << K_SKIP));
    let mut mcol = vec![0u8; 64 * 64];
    for s in 0..64 {
        let mut col = vec![F8::ZERO; 64];
        col[s] = F8(1);
        ntt_s.inverse(&mut col);
        ntt_l.forward(&mut col);
        for i in 0..64 {
            mcol[s * 64 + i] = col[i].0;
        }
    }
    let mut f8mul = vec![0u8; 256 * 256];
    for x in 0..256usize {
        for y in 0..256usize {
            f8mul[x * 256 + y] = (F8(x as u8) * F8(y as u8)).0;
        }
    }
    (mcol, f8mul)
}

struct Reader<'a> {
    b: &'a [u8],
    o: usize,
}
impl<'a> Reader<'a> {
    fn u64(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.b[self.o..self.o + 8].try_into().unwrap());
        self.o += 8;
        v
    }
    fn u64s(&mut self) -> Vec<u64> {
        let n = self.u64() as usize;
        (0..n).map(|_| self.u64()).collect()
    }
    fn f128(&mut self) -> F128 {
        let lo = self.u64();
        let hi = self.u64();
        F128 { lo, hi }
    }
    fn f256(&mut self) -> F256 {
        let c0 = self.f128();
        let c1 = self.f128();
        F256::new(c0, c1)
    }
    fn f128s(&mut self) -> Vec<F128> {
        let n = self.u64() as usize;
        (0..n).map(|_| self.f128()).collect()
    }
    fn hash(&mut self) -> [u8; 32] {
        let h: [u8; 32] = self.b[self.o..self.o + 32].try_into().unwrap();
        self.o += 32;
        h
    }
    fn hashes(&mut self) -> Vec<[u8; 32]> {
        let n = self.u64() as usize;
        (0..n).map(|_| self.hash()).collect()
    }
    fn rows(&mut self) -> Vec<Vec<F128>> {
        let n_rows = self.u64() as usize;
        let row_len = self.u64() as usize;
        (0..n_rows)
            .map(|_| (0..row_len).map(|_| self.f128()).collect())
            .collect()
    }
}

struct GpuArtifacts {
    r1cs: BlockR1cs,
    pcs_params: PcsParams,
    proof: R1csProofLigerito,
    commitment: Commitment,
    prove_secs: f64,
}

/// Prove on the GPU at `m = 14 + n_blocks_log`, parse the flat stream into the
/// typed proof. `dump_z` optionally writes the packed witness for host replay.
fn gpu_prove(n_blocks_log: usize, dump_z: Option<&str>) -> GpuArtifacts {
    let r1cs = build_block_r1cs(n_blocks_log);
    let m = r1cs.m;
    let pcs_params = PcsParams {
        m,
        log_inv_rate: 1,
        log_batch_size: 6,
        profile: Default::default(),
        num_lanes: None,
        merkle_hash: CUDA_HASH,
    };
    let cfg = pcs_params
        .ligerito_prover_config()
        .unwrap_or_else(|_| panic!("no fast ligerito config for m={m}"));
    assert!(
        cfg.fold_grinding_bits.iter().all(|&b| b == 0),
        "the F256 ladder never fold-grinds"
    );

    let digest = r1cs.statement_digest();
    let matrices = BLAKE3_CSC_MATRICES.get_or_init(|| {
        let (a_col_ptr, a_rows) = csc_from_rows(&r1cs.a_0);
        let (b_col_ptr, b_rows) = csc_from_rows(&r1cs.b_0);
        CscMatrices {
            a_col_ptr,
            a_rows,
            b_col_ptr,
            b_rows,
        }
    });
    let (mcol, f8mul) = zerocheck_tables();

    let to_i32 = |v: &[usize]| -> Vec<i32> { v.iter().map(|&x| x as i32).collect() };
    let log_inv_rates = to_i32(&cfg.log_inv_rates);
    let recursive_ks = to_i32(&cfg.recursive_ks);
    let queries = to_i32(&cfg.queries);
    let grinding_bits = to_i32(&cfg.grinding_bits);
    let claim_batch = to_i32(&cfg.claim_batch_grinding_bits);
    let consistency_batch = to_i32(&cfg.consistency_batch_grinding_bits);
    let ood_samples = to_i32(&cfg.ood_samples);
    let r_steps = cfg.recursive_steps;

    // The 128-bit FS grinding schedule the profile selects (0 = site absent).
    let zc = pcs_params.zerocheck_grinding();
    let lc = pcs_params.lincheck_grinding();
    let og = pcs_params.opening_grinding();
    let opt = |b: Option<u32>| b.map_or(0, |x| x as i32);

    let dump_c = dump_z.map(|p| CString::new(p).unwrap());
    let params = ProveParams {
        m: m as i32,
        statement_digest: digest.as_ptr(),
        domain: DOMAIN.as_ptr(),
        domain_len: DOMAIN.len() as u32,
        a_col_ptr: matrices.a_col_ptr.as_ptr(),
        a_rows: matrices.a_rows.as_ptr(),
        a_nnz: matrices.a_rows.len() as u32,
        b_col_ptr: matrices.b_col_ptr.as_ptr(),
        b_rows: matrices.b_rows.as_ptr(),
        b_nnz: matrices.b_rows.len() as u32,
        const_pin_col: r1cs.const_pin.map_or(-1, |c| c as i32),
        useful_bits: r1cs.useful_bits as i32,
        k_log: r1cs.k_log as i32,
        zc_mcol: mcol.as_ptr(),
        zc_f8mul: f8mul.as_ptr(),
        initial_k: cfg.initial_k as i32,
        num_levels: log_inv_rates.len() as i32,
        log_inv_rates: log_inv_rates.as_ptr(),
        recursive_ks: recursive_ks.as_ptr(),
        queries: queries.as_ptr(),
        grinding_bits: grinding_bits.as_ptr(),
        claim_batch_grinding_bits: claim_batch.as_ptr(),
        consistency_batch_grinding_bits: consistency_batch.as_ptr(),
        ood_samples: ood_samples.as_ptr(),
        recursive_steps: r_steps as i32,
        zc_initial_bits: opt(zc.initial_bits(m)),
        zc_skip_bits: opt(zc.skip_bits()),
        zc_round_bits: opt(zc.multilinear_round_bits()),
        lc_alpha_bits: opt(lc.alpha_bits()),
        lc_beta_bits: opt(lc.beta_bits()),
        lc_round_bits: opt(lc.multilinear_round_bits()),
        lc_skip_bits: opt(lc.skip_bits(K_SKIP)),
        rs_bits: og.ring_switch_bits as i32,
        gamma_bits: og.claim_batch_bits as i32, // 2 claims > 1 → the batch grinds
        dump_z_path: dump_c.as_ref().map_or(null(), |c| c.as_ptr()),
    };

    let t0 = Instant::now();
    let mut out: *mut u8 = null_mut();
    let mut out_len: usize = 0;
    let rc = unsafe { flock_cuda_prove_blake3(&params, &mut out, &mut out_len) };
    assert_eq!(rc, 0, "CUDA prover returned error {rc} at m={m}");
    let bytes = unsafe { from_raw_parts(out, out_len) }.to_vec();
    unsafe { flock_cuda_free(out) };
    let t_prove = t0.elapsed();

    // ---- parse the flat stream (must mirror prove_ffi.cu::FfiWriter) ----
    let mut r = Reader { b: &bytes, o: 0 };
    let cap = r.hashes();
    let round1_ab = r.f128s();
    let round1_c = r.f128s();
    let n_mlv = r.u64() as usize;
    let multilinear_rounds: Vec<(F128, F128)> = (0..n_mlv).map(|_| (r.f128(), r.f128())).collect();
    let final_a_eval = r.f128();
    let final_b_eval = r.f128();
    let final_c_eval = r.f128();
    let zc_nonces = r.u64s();
    let n_lc = r.u64() as usize;
    let lc_rounds: Vec<(F128, F128)> = (0..n_lc).map(|_| (r.f128(), r.f128())).collect();
    let z_partial = r.f128s();
    let lc_nonces = r.u64s();
    let shat_ab = r.f128s();
    let rs_nonce_ab = r.u64();
    let shat_c = r.f128s();
    let rs_nonce_c = r.u64();
    let batching_nonces = r.u64s();
    let n_rcaps = r.u64() as usize;
    let recursive_caps: Vec<Vec<[u8; 32]>> = (0..n_rcaps).map(|_| r.hashes()).collect();
    let n_opens = r.u64() as usize;
    assert_eq!(n_opens, r_steps + 1, "level opens = r+1");
    let mut opens: Vec<(Vec<Vec<F128>>, Vec<[u8; 32]>)> = (0..n_opens)
        .map(|_| {
            let rows = r.rows();
            let proof = r.hashes();
            (rows, proof)
        })
        .collect();
    let yr = r.f128s();
    let n_sc = r.u64() as usize;
    let sumcheck_transcript_f256: Vec<SumcheckMessage256> = (0..n_sc)
        .map(|_| SumcheckMessage256 {
            u_0: r.f256(),
            u_2: r.f256(),
        })
        .collect();
    let ood_values = r.f128s();
    let grinding_nonces = r.u64s();
    let claim_batch_grinding_nonces = r.u64s();
    let consistency_batch_grinding_nonces = r.u64s();
    assert_eq!(r.o, bytes.len(), "trailing bytes in FFI stream");

    let (initial_rows, initial_mp) = opens.remove(0);
    let (final_rows, final_mp) = opens.pop().expect("final open");
    let recursive_proofs: Vec<RecursiveProof> = opens
        .into_iter()
        .map(|(rows, mp)| RecursiveProof {
            opened_rows: rows,
            merkle_proof: mp,
        })
        .collect();

    let proof = R1csProofLigerito {
        zerocheck: ZerocheckProof {
            round1_ab,
            round1_c,
            multilinear_rounds,
            final_a_eval,
            final_b_eval,
            final_c_eval,
            grinding_nonces: zc_nonces,
        },
        lincheck: LincheckProof {
            rounds: lc_rounds,
            z_partial,
            matrix_evals: Vec::new(),
            grinding_nonces: lc_nonces,
        },
        pcs_open: BatchOpeningProofLigerito {
            ring_switches: vec![
                RingSwitchProof {
                    s_hat_v: shat_ab,
                    grinding_nonce: rs_nonce_ab,
                },
                RingSwitchProof {
                    s_hat_v: shat_c,
                    grinding_nonce: rs_nonce_c,
                },
            ],
            batching_nonces,
            ligerito: LigeritoProof {
                initial_cap: cap.clone(),
                initial_proof: RecursiveProof {
                    opened_rows: initial_rows,
                    merkle_proof: initial_mp,
                },
                recursive_caps,
                recursive_proofs,
                final_proof: FinalProof {
                    yr,
                    opened_rows: final_rows,
                    merkle_proof: final_mp,
                },
                sumcheck_transcript: Vec::new(),
                sumcheck_transcript_f256,
                grinding_nonces,
                ood_values,
                fold_grinding_nonces: Vec::new(),
                claim_batch_grinding_nonces,
                consistency_batch_grinding_nonces,
            },
        },
    };
    GpuArtifacts {
        r1cs,
        pcs_params: pcs_params.clone(),
        proof,
        commitment: Commitment {
            cap,
            params: pcs_params,
        },
        prove_secs: t_prove.as_secs_f64(),
    }
}

/// Full roundtrip: GPU prove, Rust verify; with `tamper`, also check that two
/// corrupted variants are rejected.
fn roundtrip<const N_BLOCKS_LOG: usize, const TAMPER: bool>() {
    let _test_guard = GPU_TEST_LOCK.lock().expect("GPU test lock poisoned");
    let warmup_secs = gpu_prove(N_BLOCKS_LOG, None).prove_secs;
    let GpuArtifacts {
        r1cs,
        pcs_params,
        proof,
        commitment,
        prove_secs,
    } = gpu_prove(N_BLOCKS_LOG, None);
    let m = r1cs.m;
    let lc_circuit = SparseMatrixCircuit::new(&r1cs.a_0, &r1cs.b_0).with_const_pin(r1cs.const_pin);
    let t1 = Instant::now();
    let mut ch_v = FsChallenger::with_hash(DOMAIN, CUDA_HASH);
    let claim = verify_ligerito(
        &r1cs,
        &commitment,
        &proof,
        &lc_circuit,
        &pcs_params,
        &mut ch_v,
    )
    .unwrap_or_else(|e| panic!("Rust verifier rejected the GPU proof at m={m}: {e:?}"));
    println!(
        "GPU proof verified: m={m}, warmup {:.4}s, steady prove(+glue) {:.4}s, verify {:.4}s, ab claim {:016x}:{:016x}",
        warmup_secs,
        prove_secs,
        t1.elapsed().as_secs_f64(),
        claim.ab.value.hi,
        claim.ab.value.lo
    );

    if TAMPER {
        // Flip one bit of the final-level clear polynomial -> reject.
        let mut bad = proof.clone();
        bad.pcs_open.ligerito.final_proof.yr[0].lo ^= 1;
        let mut ch_t = FsChallenger::with_hash(DOMAIN, CUDA_HASH);
        assert!(
            verify_ligerito(
                &r1cs,
                &commitment,
                &bad,
                &lc_circuit,
                &pcs_params,
                &mut ch_t
            )
            .is_err(),
            "verifier accepted a tampered GPU proof"
        );
        // Corrupt one zerocheck round message -> transcript replay rejects.
        let mut bad = proof.clone();
        bad.zerocheck.multilinear_rounds[0].0.hi ^= 1;
        let mut ch_t = FsChallenger::with_hash(DOMAIN, CUDA_HASH);
        assert!(
            verify_ligerito(
                &r1cs,
                &commitment,
                &bad,
                &lc_circuit,
                &pcs_params,
                &mut ch_t
            )
            .is_err(),
            "verifier accepted a zerocheck-tampered GPU proof"
        );
    }
}

#[test]
#[ignore] // needs an sm_120 GPU; run explicitly with --ignored
fn gpu_roundtrip_m22() {
    roundtrip::<8, true>();
}

#[test]
#[ignore] // needs an sm_120 GPU; run explicitly with --ignored
fn gpu_roundtrip_m32() {
    roundtrip::<18, false>();
}

#[test]
#[ignore] // needs an sm_120 GPU; run explicitly with --ignored
fn gpu_roundtrip_m33() {
    roundtrip::<19, false>();
}

#[test]
#[ignore] // needs an sm_120 GPU; run explicitly with --ignored
fn gpu_roundtrip_m34() {
    roundtrip::<20, false>();

    for _ in 0..5 {
        roundtrip::<20, false>();
    }
}

/// Debug harness: prove the SAME witness on the GPU and in Rust, then report
/// the first divergent proof field.
#[test]
#[ignore] // needs an sm_120 GPU; run explicitly with --ignored
fn gpu_debug_diff_m22() {
    gpu_debug_diff::<22>();
}

#[test]
#[ignore] // needs an sm_120 GPU; run explicitly with --ignored
fn gpu_debug_diff_m33() {
    gpu_debug_diff::<33>();
}

#[test]
#[ignore] // needs an sm_120 GPU; run explicitly with --ignored
fn gpu_debug_diff_m34() {
    gpu_debug_diff::<34>();
}

fn gpu_debug_diff<const M: usize>() {
    const { assert!(M >= 17, "need m >= 17 (n_blocks_log >= 3)") };
    let m = M;
    let zpath = format!("/tmp/ffi_z_m{m}.bin");
    let art = gpu_prove(m - 14, Some(&zpath));
    let zb = read(&zpath).expect("witness dump missing");
    assert_eq!(zb.len(), (1usize << (m - 7)) * 16, "witness dump size");
    let z: Vec<F128> = zb
        .chunks_exact(16)
        .map(|c| F128 {
            lo: u64::from_le_bytes(c[0..8].try_into().unwrap()),
            hi: u64::from_le_bytes(c[8..16].try_into().unwrap()),
        })
        .collect();

    let mut ch = FsChallenger::with_hash(DOMAIN, CUDA_HASH);
    let (rp, rcomm, _claim) = prove_ligerito(&art.r1cs, z, &art.pcs_params, &mut ch);
    let gp = &art.proof;

    fn first_diff<T: PartialEq + Debug>(name: &str, r: &[T], g: &[T]) {
        if r.len() != g.len() {
            panic!("{name}: len rust {} vs gpu {}", r.len(), g.len());
        }
        for (i, (a, b)) in r.iter().zip(g.iter()).enumerate() {
            if a != b {
                panic!("{name}[{i}]: rust {a:?} vs gpu {b:?}");
            }
        }
        println!("  {name}: OK ({} entries)", r.len());
    }

    first_diff("commitment.cap", &rcomm.cap, &art.commitment.cap);
    first_diff(
        "zc.round1_ab",
        &rp.zerocheck.round1_ab,
        &gp.zerocheck.round1_ab,
    );
    first_diff(
        "zc.round1_c",
        &rp.zerocheck.round1_c,
        &gp.zerocheck.round1_c,
    );
    first_diff(
        "zc.multilinear_rounds",
        &rp.zerocheck.multilinear_rounds,
        &gp.zerocheck.multilinear_rounds,
    );
    first_diff(
        "zc.grinding_nonces",
        &rp.zerocheck.grinding_nonces,
        &gp.zerocheck.grinding_nonces,
    );
    assert_eq!(
        rp.zerocheck.final_a_eval, gp.zerocheck.final_a_eval,
        "zc.final_a"
    );
    assert_eq!(
        rp.zerocheck.final_b_eval, gp.zerocheck.final_b_eval,
        "zc.final_b"
    );
    assert_eq!(
        rp.zerocheck.final_c_eval, gp.zerocheck.final_c_eval,
        "zc.final_c"
    );
    first_diff("lc.rounds", &rp.lincheck.rounds, &gp.lincheck.rounds);
    first_diff(
        "lc.z_partial",
        &rp.lincheck.z_partial,
        &gp.lincheck.z_partial,
    );
    first_diff(
        "lc.grinding_nonces",
        &rp.lincheck.grinding_nonces,
        &gp.lincheck.grinding_nonces,
    );
    for (i, (r, g)) in rp
        .pcs_open
        .ring_switches
        .iter()
        .zip(gp.pcs_open.ring_switches.iter())
        .enumerate()
    {
        first_diff(&format!("rs[{i}].s_hat_v"), &r.s_hat_v, &g.s_hat_v);
        assert_eq!(r.grinding_nonce, g.grinding_nonce, "rs[{i}].grinding_nonce");
    }
    first_diff(
        "batching_nonces",
        &rp.pcs_open.batching_nonces,
        &gp.pcs_open.batching_nonces,
    );
    let (rl, gl) = (&rp.pcs_open.ligerito, &gp.pcs_open.ligerito);
    first_diff("lig.initial_cap", &rl.initial_cap, &gl.initial_cap);
    first_diff(
        "lig.sumcheck_transcript_f256",
        &rl.sumcheck_transcript_f256,
        &gl.sumcheck_transcript_f256,
    );
    first_diff("lig.ood_values", &rl.ood_values, &gl.ood_values);
    first_diff(
        "lig.grinding_nonces",
        &rl.grinding_nonces,
        &gl.grinding_nonces,
    );
    first_diff(
        "lig.claim_batch_grinding_nonces",
        &rl.claim_batch_grinding_nonces,
        &gl.claim_batch_grinding_nonces,
    );
    first_diff(
        "lig.consistency_batch_grinding_nonces",
        &rl.consistency_batch_grinding_nonces,
        &gl.consistency_batch_grinding_nonces,
    );
    assert_eq!(
        rl.recursive_caps.len(),
        gl.recursive_caps.len(),
        "recursive_caps count"
    );
    for (i, (r, g)) in rl
        .recursive_caps
        .iter()
        .zip(gl.recursive_caps.iter())
        .enumerate()
    {
        first_diff(&format!("lig.rcap[{i}]"), r, g);
    }
    first_diff(
        "lig.initial.rows",
        &rl.initial_proof.opened_rows,
        &gl.initial_proof.opened_rows,
    );
    first_diff(
        "lig.initial.mp",
        &rl.initial_proof.merkle_proof,
        &gl.initial_proof.merkle_proof,
    );
    assert_eq!(
        rl.recursive_proofs.len(),
        gl.recursive_proofs.len(),
        "recursive_proofs count"
    );
    for (i, (r, g)) in rl
        .recursive_proofs
        .iter()
        .zip(gl.recursive_proofs.iter())
        .enumerate()
    {
        first_diff(
            &format!("lig.rec[{i}].rows"),
            &r.opened_rows,
            &g.opened_rows,
        );
        first_diff(
            &format!("lig.rec[{i}].mp"),
            &r.merkle_proof,
            &g.merkle_proof,
        );
    }
    first_diff("lig.final.yr", &rl.final_proof.yr, &gl.final_proof.yr);
    first_diff(
        "lig.final.rows",
        &rl.final_proof.opened_rows,
        &gl.final_proof.opened_rows,
    );
    first_diff(
        "lig.final.mp",
        &rl.final_proof.merkle_proof,
        &gl.final_proof.merkle_proof,
    );
    println!("no divergence found (proofs identical at m={m})");
}

mod union_tests {
    use super::*;
    use flock_core::{
        circuit::{Cell, CellSlot, Circuit, WiringProof},
        lincheck::LincheckCircuit,
        pcs::{
            Commitment, MergedOpenProof,
            jagged::{FrobeniusAssistProof, MultipointTwistedProof},
            ligerito::{LigeritoProfile, SumcheckMessage},
        },
        product_gkr::{BatchedLayerProof, ProductGkrBatchedProof},
        proof::{BooleanPiopProof, R1csProofCircuitMerged},
        schedule::{IoWord, Registry, TableType},
        union::UnionInstance,
        verifier::verify_ligerito_union_circuit,
    };
    use flock_cuda_ffi::union_ffi::{
        FLOCK_MAX_LADDERS, FLOCK_MAX_STRATA, FLOCK_UNION_ABI_VERSION, FlockCellSlotDesc,
        FlockCellSlotKind, FlockF128, FlockGrindingConfig, FlockHashKind, FlockLiveInterval,
        FlockPaddingRun, FlockPcsConfig, FlockPcsProfileKind, FlockQInput, FlockTableDesc,
        FlockUnionCtxConfig, FlockWiringDesc, UnionGpuContext,
    };

    const UNION_DOMAIN: &[u8] = b"ordinary-bn254-groth16";

    struct UnionReader<'a> {
        b: &'a [u8],
        o: usize,
    }

    impl<'a> UnionReader<'a> {
        fn u8(&mut self) -> u8 {
            let v = self.b[self.o];
            self.o += 1;
            v
        }
        fn u32(&mut self) -> u32 {
            let v = u32::from_le_bytes(self.b[self.o..self.o + 4].try_into().unwrap());
            self.o += 4;
            v
        }
        fn u64(&mut self) -> u64 {
            let v = u64::from_le_bytes(self.b[self.o..self.o + 8].try_into().unwrap());
            self.o += 8;
            v
        }
        fn u64s(&mut self) -> Vec<u64> {
            let n = self.u64() as usize;
            (0..n).map(|_| self.u64()).collect()
        }
        fn f128(&mut self) -> F128 {
            let lo = self.u64();
            let hi = self.u64();
            F128 { lo, hi }
        }
        fn f256(&mut self) -> F256 {
            let c0 = self.f128();
            let c1 = self.f128();
            F256::new(c0, c1)
        }
        fn f128s(&mut self) -> Vec<F128> {
            let n = self.u64() as usize;
            (0..n).map(|_| self.f128()).collect()
        }
        fn f128_pairs(&mut self) -> Vec<(F128, F128)> {
            let n = self.u64() as usize;
            (0..n).map(|_| (self.f128(), self.f128())).collect()
        }
        fn hash(&mut self) -> [u8; 32] {
            let h: [u8; 32] = self.b[self.o..self.o + 32].try_into().unwrap();
            self.o += 32;
            h
        }
        fn hashes(&mut self) -> Vec<[u8; 32]> {
            let n = self.u64() as usize;
            (0..n).map(|_| self.hash()).collect()
        }
        fn rows(&mut self) -> Vec<Vec<F128>> {
            let n_rows = self.u64() as usize;
            (0..n_rows)
                .map(|_| {
                    let row_len = self.u64() as usize;
                    (0..row_len).map(|_| self.f128()).collect()
                })
                .collect()
        }
        fn ligerito_proof(&mut self) -> LigeritoProof {
            let initial_cap = self.hashes();
            let initial_proof = RecursiveProof {
                opened_rows: self.rows(),
                merkle_proof: self.hashes(),
            };
            let n_rec_caps = self.u64() as usize;
            let recursive_caps = (0..n_rec_caps).map(|_| self.hashes()).collect();
            let n_rec = self.u64() as usize;
            let recursive_proofs = (0..n_rec)
                .map(|_| RecursiveProof {
                    opened_rows: self.rows(),
                    merkle_proof: self.hashes(),
                })
                .collect();
            let final_proof = FinalProof {
                yr: self.f128s(),
                opened_rows: self.rows(),
                merkle_proof: self.hashes(),
            };
            let n_sc = self.u64() as usize;
            let sumcheck_transcript = (0..n_sc)
                .map(|_| SumcheckMessage {
                    u_0: self.f128(),
                    u_2: self.f128(),
                })
                .collect();
            let n_sc256 = self.u64() as usize;
            let sumcheck_transcript_f256 = (0..n_sc256)
                .map(|_| SumcheckMessage256 {
                    u_0: self.f256(),
                    u_2: self.f256(),
                })
                .collect();
            let grinding_nonces = self.u64s();
            let ood_values = self.f128s();
            let fold_grinding_nonces = self.u64s();
            let claim_batch_grinding_nonces = self.u64s();
            let consistency_batch_grinding_nonces = self.u64s();
            LigeritoProof {
                initial_cap,
                initial_proof,
                recursive_caps,
                recursive_proofs,
                final_proof,
                sumcheck_transcript,
                sumcheck_transcript_f256,
                grinding_nonces,
                ood_values,
                fold_grinding_nonces,
                claim_batch_grinding_nonces,
                consistency_batch_grinding_nonces,
            }
        }
        fn union_proof_and_commitment(&mut self) -> (R1csProofCircuitMerged, Commitment) {
            let has_bool = self.u8();
            assert_eq!(has_bool, 1, "expected boolean Some(...)");
            let zerocheck = ZerocheckProof {
                round1_ab: self.f128s(),
                round1_c: self.f128s(),
                multilinear_rounds: self.f128_pairs(),
                final_a_eval: self.f128(),
                final_b_eval: self.f128(),
                final_c_eval: self.f128(),
                grinding_nonces: self.u64s(),
            };
            let lincheck = LincheckProof {
                rounds: self.f128_pairs(),
                z_partial: self.f128s(),
                matrix_evals: self.f128_pairs(),
                grinding_nonces: self.u64s(),
            };
            let has_elem = self.u8();
            assert_eq!(has_elem, 0, "expected element None");

            let top_lhs = self.f128();
            let top_rhs = self.f128();
            let n_layers = self.u64() as usize;
            let layers = (0..n_layers)
                .map(|_| BatchedLayerProof {
                    rounds: self.f128_pairs(),
                    vl0: self.f128(),
                    vl1: self.f128(),
                    vr0: self.f128(),
                    vr1: self.f128(),
                })
                .collect();
            let f_eval = self.f128();
            let g_eval = self.f128();
            let s_sigma_eval = self.f128();
            let gkr_nonces = self.u64s();
            let gather = self.f128s();
            let wiring = WiringProof {
                gkr: ProductGkrBatchedProof {
                    top_lhs,
                    top_rhs,
                    layers,
                    f_eval,
                    g_eval,
                    s_sigma_eval,
                    grinding_nonces: gkr_nonces,
                },
                gather,
            };

            let n_rs = self.u64() as usize;
            let ring_switches = (0..n_rs)
                .map(|_| RingSwitchProof {
                    s_hat_v: self.f128s(),
                    grinding_nonce: self.u64(),
                })
                .collect();
            let batching_nonces = self.u64s();
            let merged_rounds = self.f128_pairs();
            let merged_round_nonces = self.u64s();
            let q_eval = self.f128();
            let n_mp_vals = self.u64() as usize;
            let values = (0..n_mp_vals).map(|_| self.f128s()).collect();
            let group_values = self.f128s();
            let gamma_grinding_nonce = self.u64();
            let mp_rounds = self.f128_pairs();
            let round_grinding_nonces = self.u64s();
            let anchor_v = self.f128();
            let anchor_rounds = self.f128_pairs();
            let anchor_nonces = self.u64s();
            let frobenius = MultipointTwistedProof {
                values,
                group_values,
                gamma_grinding_nonce,
                rounds: mp_rounds,
                round_grinding_nonces,
                anchor: FrobeniusAssistProof {
                    v: anchor_v,
                    rounds: anchor_rounds,
                    grinding_nonces: anchor_nonces,
                },
            };

            let inner_rs_n = self.u64() as usize;
            let inner_ring_switches = (0..inner_rs_n)
                .map(|_| RingSwitchProof {
                    s_hat_v: self.f128s(),
                    grinding_nonce: self.u64(),
                })
                .collect();
            let inner_batch_nonces = self.u64s();
            let inner_lig = self.ligerito_proof();
            let inner = BatchOpeningProofLigerito {
                ring_switches: inner_ring_switches,
                batching_nonces: inner_batch_nonces,
                ligerito: inner_lig,
            };

            let pcs_open = MergedOpenProof {
                ring_switches,
                batching_nonces,
                merged_rounds,
                merged_round_nonces,
                q_eval,
                frobenius,
                inner,
            };

            let cap = self.hashes();
            let m = self.u64() as usize;
            let log_inv_rate = self.u64() as usize;
            let log_batch_size = self.u64() as usize;
            let profile = match self.u32() {
                0 => LigeritoProfile::Fast,
                1 => LigeritoProfile::Fast100,
                2 => LigeritoProfile::Slim,
                3 => LigeritoProfile::Slim100,
                4 => LigeritoProfile::Secure,
                5 => LigeritoProfile::FastAffine,
                6 => LigeritoProfile::SlimAffine,
                other => panic!("unexpected LigeritoProfile variant {other}"),
            };
            let has_lanes = self.u8();
            let num_lanes = if has_lanes == 1 {
                Some(self.u64() as usize)
            } else {
                None
            };
            let merkle_hash = match self.u32() {
                0 => HashKind::Sha256,
                1 => HashKind::Blake3,
                other => panic!("unexpected HashKind variant {other}"),
            };
            assert_eq!(self.o, self.b.len(), "trailing bytes in GPU union proof");

            let proof = R1csProofCircuitMerged {
                boolean: Some(BooleanPiopProof { zerocheck, lincheck }),
                element: None,
                wiring,
                pcs_open,
            };
            let commitment = Commitment {
                cap,
                params: PcsParams {
                    m,
                    log_inv_rate,
                    log_batch_size,
                    profile,
                    num_lanes,
                    merkle_hash,
                },
            };
            (proof, commitment)
        }
    }

    fn csr_from_sparse(m: &SparseBinaryMatrix) -> (Vec<u32>, Vec<u32>) {
        let nnz: usize = m.rows.iter().map(Vec::len).sum();
        let mut row_ptr = Vec::with_capacity(m.num_rows + 1);
        let mut col_idx = Vec::with_capacity(nnz);
        row_ptr.push(0u32);
        for row in m.rows.iter() {
            for &c in row {
                col_idx.push(c as u32);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        (row_ptr, col_idx)
    }

    fn union_roundtrip(
        nu: usize,
        counts: Vec<usize>,
        expected_dense_m: usize,
        use_chunk_cb: bool,
        with_public: bool,
    ) {
        let _test_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let r1cs = build_block_r1cs(3);
        let schema = vec![IoWord::input(0), IoWord::output(2)];
        let ty0 = TableType::from_block_r1cs(&r1cs).with_io_schema(schema.clone());
        let ty1 = TableType::from_block_r1cs(&r1cs).with_io_schema(schema);
        let registry = Registry::new(vec![ty0, ty1], nu);
        let union = UnionInstance::new(&registry, counts.clone());
        assert_eq!(union.dense_m(), expected_dense_m);

        let params = PcsParams {
            m: union.dense_m(),
            log_inv_rate: 1,
            log_batch_size: 6,
            profile: LigeritoProfile::FastAffine,
            num_lanes: union.commit_lanes(6),
            merkle_hash: HashKind::Blake3,
        };
        assert!(params.ligerito_prover_config().is_ok());

        let n0 = counts[0];
        let n1 = counts[1];
        let wired_rows = n0.min(n1);
        let num_public = if with_public { n0 } else { 0 };
        let pub_slot = 4usize; // 4 gate cell-slots (2 types * 2 io_schema words), then public slot 4
        let mut wires = Vec::with_capacity((if with_public { n0 } else { 0 }) + wired_rows);
        if with_public {
            for r in 0..n0 {
                wires.push(vec![Cell::new(pub_slot, r), Cell::new(0, r)]);
            }
        }
        for r in 0..wired_rows {
            wires.push(vec![Cell::new(1, r), Cell::new(2, r)]);
        }
        let circuit = Circuit::new(&registry, counts.clone(), num_public, wires)
            .unwrap()
            .with_unwired_pruned()
            .with_public_columns_opened()
            .with_live_slots_packed();

        let dense_words = union.dense_words();
        let mut q = vec![F128::ZERO; dense_words];
        let slots = union.boolean_dense_slots();
        let s0_start = slots[0].dense_word_start;
        let s0_len = slots[0].used_cols * n0;
        let s1_start = slots[1].dense_word_start;
        let s1_len = slots[1].used_cols * n1;

        b3::generate_z_dense_into_indexed(n0, &mut q[s0_start..s0_start + s0_len], |idx| {
            let cv = [
                (idx as u32).wrapping_add(0x1001),
                0x2002_0000u32,
                0x3003_0000u32,
                0x4004_0000u32,
                0x5005_0000u32,
                0x6006_0000u32,
                0x7007_0000u32,
                0x8008_0000u32,
            ];
            let msg = [idx as u32; 16];
            (cv, msg, idx as u64, 64u32, 0u32)
        });
        let s0_out_lo: Vec<F128> = q[s0_start + 2 * n0..s0_start + 3 * n0].to_vec();
        b3::generate_z_dense_into_indexed(n1, &mut q[s1_start..s1_start + s1_len], |idx| {
            let cv = if idx < wired_rows {
                let w = s0_out_lo[idx];
                [
                    w.lo as u32,
                    (w.lo >> 32) as u32,
                    w.hi as u32,
                    (w.hi >> 32) as u32,
                    0x1111_1111u32,
                    0x2222_2222u32,
                    0x3333_3333u32,
                    0x4444_4444u32,
                ]
            } else {
                [0x9999_0000u32.wrapping_add(idx as u32); 8]
            };
            let msg = [idx as u32 ^ 0xA5A5_5A5A; 16];
            (cv, msg, (idx as u64) + 1000, 64u32, 0u32)
        });
        let public: Vec<F128> = if with_public {
            q[s0_start..s0_start + n0].to_vec()
        } else {
            Vec::new()
        };

        // Build FlockUnionCtxConfig
        let mut csr_storage = Vec::with_capacity(2);
        let mut table_descs = Vec::with_capacity(2);
        for t in 0..2 {
            let ty = &registry.types()[t];
            let slot = &registry.slots()[t];
            let ds = &slots[t];
            let (a_rp, a_ci) = csr_from_sparse(&ty.a_0);
            let (b_rp, b_ci) = csr_from_sparse(&ty.b_0);
            let a_nnz = a_ci.len() as u64;
            let b_nnz = b_ci.len() as u64;
            csr_storage.push((a_rp, a_ci, b_rp, b_ci));
            let (a_rp, a_ci, b_rp, b_ci) = csr_storage.last().unwrap();
            table_descs.push(FlockTableDesc {
                k_log: ty.k_log as u32,
                useful_bits: ty.useful_bits as u32,
                slot_offset_bits: slot.offset as u64,
                n_t: counts[t] as u64,
                dense_word_start: ds.dense_word_start as u64,
                used_cols: ds.used_cols as u32,
                const_pin_col: ty.const_pin.map(|c| c as i32).unwrap_or(-1),
                slot_prefix: slot.prefix as u64,
                slot_prefix_bits: slot.prefix_bits as u32,
                _pad0: 0,
                a_num_rows: ty.a_0.num_rows as u32,
                a_num_cols: ty.a_0.num_cols as u32,
                a_nnz,
                a_row_ptr: a_rp.as_ptr(),
                a_col_idx: a_ci.as_ptr(),
                a_csc_col_ptr: null(),
                a_csc_row_idx: null(),
                b_num_rows: ty.b_0.num_rows as u32,
                b_num_cols: ty.b_0.num_cols as u32,
                b_nnz,
                b_row_ptr: b_rp.as_ptr(),
                b_col_idx: b_ci.as_ptr(),
                b_csc_col_ptr: null(),
                b_csc_row_idx: null(),
            });
        }

        let bool_pad = union.boolean_padding_spec();
        let bool_runs: Vec<FlockPaddingRun> = bool_pad
            .runs()
            .iter()
            .map(|r| FlockPaddingRun {
                k_log: r.k_log as u32,
                _pad0: 0,
                useful_bits_per_block: r.useful_bits_per_block as u64,
                n_blocks: r.n_blocks as u64,
            })
            .collect();
        let union_runs: Vec<FlockPaddingRun> = union
            .padding_spec()
            .runs()
            .iter()
            .map(|r| FlockPaddingRun {
                k_log: r.k_log as u32,
                _pad0: 0,
                useful_bits_per_block: r.useful_bits_per_block as u64,
                n_blocks: r.n_blocks as u64,
            })
            .collect();
        let live_intervals: Vec<FlockLiveInterval> = bool_pad
            .useful_intervals()
            .into_iter()
            .map(|(start, end)| FlockLiveInterval {
                start: start as u64,
                end: end as u64,
            })
            .collect();

        let cells = circuit.cells();
        let num_cell_slots = 1usize << cells.c_bits();
        let gathered_slots: Vec<u32> = circuit.gathered_slots().into_iter().map(|i| i as u32).collect();
        let public_col_slots: Vec<u32> = circuit.public_columns().map(|(i, _)| i as u32).collect();
        let mut is_gathered = vec![false; num_cell_slots];
        for &iota in &gathered_slots {
            is_gathered[iota as usize] = true;
        }
        let mut is_pub_col = vec![false; num_cell_slots];
        for &iota in &public_col_slots {
            is_pub_col[iota as usize] = true;
        }
        let mut cell_slots = Vec::with_capacity(num_cell_slots);
        let mut gkr_owner_slots = vec![0u32; num_cell_slots];
        for (iota, slot_kind) in cells.slots().iter().enumerate() {
            let gkr_slot = circuit.gkr_slot(iota);
            gkr_owner_slots[gkr_slot] = iota as u32;
            let desc = match *slot_kind {
                CellSlot::Gate { ty, word } => {
                    let reg_slot = registry.slots()[ty];
                    let reg_ty = &registry.types()[ty];
                    FlockCellSlotDesc {
                        kind: FlockCellSlotKind::Gate as u8,
                        pruned: u8::from(!is_gathered[iota] && !is_pub_col[iota]),
                        is_gathered: u8::from(is_gathered[iota]),
                        is_public_col: u8::from(is_pub_col[iota]),
                        ty_or_pub_idx: ty as u32,
                        word_col: word.word_col as u32,
                        gkr_slot: gkr_slot as u32,
                        live_count: counts[ty].min(1usize << nu) as u64,
                        dense_q_base: union.dense_col_base(ty, word.word_col).unwrap() as u64,
                        padded_word_base: cells.gate_word_addr(iota, 0) as u64,
                        slot_prefix: reg_slot.prefix as u64,
                        slot_prefix_bits: reg_slot.prefix_bits as u32,
                        col_bits: (reg_ty.k_log - 7) as u32,
                    }
                }
                CellSlot::Public { s } => FlockCellSlotDesc {
                    kind: FlockCellSlotKind::Public as u8,
                    pruned: 0,
                    is_gathered: 0,
                    is_public_col: 0,
                    ty_or_pub_idx: s as u32,
                    word_col: 0,
                    gkr_slot: gkr_slot as u32,
                    live_count: (1usize << nu).min(circuit.num_public().saturating_sub(s << nu)) as u64,
                    dense_q_base: 0,
                    padded_word_base: 0,
                    slot_prefix: 0,
                    slot_prefix_bits: 0,
                    col_bits: 0,
                },
                CellSlot::Pad => FlockCellSlotDesc {
                    kind: FlockCellSlotKind::Pad as u8,
                    gkr_slot: gkr_slot as u32,
                    ..Default::default()
                },
            };
            cell_slots.push(desc);
        }
        let gkr_live_counts: Vec<u64> = circuit
            .live_mask()
            .counts
            .into_iter()
            .map(|c| c as u64)
            .collect();
        let mut copy_class_ptr = Vec::new();
        let mut copy_class_cells = Vec::new();
        copy_class_ptr.push(0u32);
        for class in circuit.wires() {
            let start = copy_class_cells.len();
            for &cell in class {
                if !is_pub_col.get(cell >> nu).copied().unwrap_or(false) {
                    copy_class_cells.push(cell as u32);
                }
            }
            if copy_class_cells.len() - start <= 1 {
                copy_class_cells.truncate(start);
            } else {
                copy_class_ptr.push(copy_class_cells.len() as u32);
            }
        }
        let wiring = FlockWiringDesc {
            mu: cells.mu() as u32,
            c_bits: cells.c_bits() as u32,
            num_cell_slots: num_cell_slots as u32,
            num_gate_slots: cells.num_gate_slots() as u32,
            num_public_slots: cells.num_public_slots() as u32,
            _pad0: 0,
            num_public_words: circuit.num_public() as u64,
            cell_slots: cell_slots.as_ptr(),
            gkr_live_counts: gkr_live_counts.as_ptr(),
            gkr_owner_slots: gkr_owner_slots.as_ptr(),
            gathered_slots: gathered_slots.as_ptr(),
            num_gathered_slots: gathered_slots.len() as u32,
            num_public_col_slots: public_col_slots.len() as u32,
            public_col_slots: public_col_slots.as_ptr(),
            sigma: null(),
            sigma_len: 0,
            copy_class_ptr: copy_class_ptr.as_ptr(),
            copy_class_cells: copy_class_cells.as_ptr(),
            num_copy_classes: (copy_class_ptr.len() - 1) as u32,
            _pad1: 0,
            num_wired_cells: copy_class_cells.len() as u64,
        };

        let lig_cfg = params.ligerito_prover_config().unwrap();
        let num_levels = lig_cfg.queries.len();
        assert!(num_levels <= FLOCK_MAX_LADDERS);
        let mut pcs = FlockPcsConfig {
            m: params.m as u32,
            log_inv_rate: params.log_inv_rate as u32,
            log_batch_size: params.log_batch_size as u32,
            num_lanes: params.num_lanes.unwrap_or(0) as u32,
            profile: FlockPcsProfileKind::FastAffine as u32,
            merkle_hash: FlockHashKind::Blake3 as u32,
            initial_log_msg_cols: lig_cfg.initial_log_msg_cols as u32,
            initial_log_num_interleaved: lig_cfg.initial_log_num_interleaved as u32,
            initial_k: lig_cfg.initial_k as u32,
            recursive_steps: lig_cfg.recursive_steps as u32,
            num_levels: num_levels as u32,
            _pad0: 0,
            ..Default::default()
        };
        for i in 0..lig_cfg.recursive_steps {
            pcs.recursive_log_msg_cols[i] = lig_cfg.recursive_log_msg_cols[i] as u32;
            pcs.recursive_ks[i] = lig_cfg.recursive_ks[i] as u32;
        }
        for i in 0..num_levels {
            pcs.log_inv_rates[i] = lig_cfg.log_inv_rates[i] as u32;
            pcs.queries[i] = lig_cfg.queries[i] as u32;
            pcs.grinding_bits[i] = lig_cfg.grinding_bits[i] as u32;
            pcs.fold_grinding_bits[i] = lig_cfg.fold_grinding_bits[i] as u32;
            pcs.claim_batch_grinding_bits[i] = lig_cfg.claim_batch_grinding_bits[i] as u32;
            pcs.consistency_batch_grinding_bits[i] =
                lig_cfg.consistency_batch_grinding_bits[i] as u32;
            pcs.ood_samples[i] = lig_cfg.ood_samples[i] as u32;
            let sched = &lig_cfg.stratified[i];
            assert!(sched.summand_depths.len() <= FLOCK_MAX_STRATA);
            pcs.stratified[i].log_block_len = sched.log_block_len as u32;
            pcs.stratified[i].num_summands = sched.summand_depths.len() as u32;
            for (j, &d) in sched.summand_depths.iter().enumerate() {
                pcs.stratified[i].summand_depths[j] = d as u32;
            }
        }

        let m_bool = union.m_bool();
        let zc = params.zerocheck_grinding();
        let lc = params.lincheck_grinding();
        let og = params.opening_grinding();
        let gkr = params.product_gkr_grinding();
        let fold = params.matrix_fold_grinding();
        let grinding = FlockGrindingConfig {
            zc_enabled: u8::from(zc.initial_bits(m_bool).is_some()),
            elem_enabled: 0,
            _pad0: [0; 2],
            zc_initial_bits: zc.initial_bits(m_bool).unwrap_or(0),
            zc_skip_bits: zc.skip_bits().unwrap_or(0),
            zc_round_bits: zc.multilinear_round_bits().unwrap_or(0),
            lc_alpha_bits: lc.alpha_bits().unwrap_or(0),
            lc_beta_bits: lc.beta_bits().unwrap_or(0),
            lc_round_bits: lc.multilinear_round_bits().unwrap_or(0),
            lc_skip_bits: lc.skip_bits(K_SKIP).unwrap_or(0),
            elem_initial_bits: 0,
            elem_round_bits: 0,
            elem_alpha_bits: 0,
            open_ring_switch_bits: og.ring_switch_bits,
            open_claim_batch_bits: og.claim_batch_bits,
            open_merged_round_bits: og.merged_round_bits,
            open_mp_gamma_bits: og.multipoint.gamma_bits,
            open_mp_round_bits: og.multipoint.round_bits,
            open_mp_anchor_round_bits: og.multipoint.anchor_round_bits,
            gkr_fingerprint_bits: gkr.fingerprint_bits,
            gkr_lambda_bits: gkr.lambda_bits,
            gkr_round_bits: gkr.round_bits,
            gkr_close_bits: gkr.close_bits,
            fold_combination_bits: fold.combination_bits,
            fold_round_bits: fold.round_bits,
        };

        let ctx_cfg = FlockUnionCtxConfig {
            device_id: 0,
            abi_version: FLOCK_UNION_ABI_VERSION,
            max_scratch_bytes: 0,
            nu: nu as u32,
            m_total: union.m_total() as u32,
            m_bool: m_bool as u32,
            dense_m: params.m as u32,
            dense_words: dense_words as u64,
            committed_words: union.committed_words() as u64,
            registry_digest: registry.digest(),
            circuit_digest: circuit.digest(),
            domain: UNION_DOMAIN.as_ptr(),
            domain_len: UNION_DOMAIN.len() as u32,
            num_tables: 2,
            tables: table_descs.as_ptr(),
            zc_mcol: null(),
            zc_f8mul: null(),
            bool_padding_runs: bool_runs.as_ptr(),
            num_bool_padding_runs: bool_runs.len() as u32,
            num_union_padding_runs: union_runs.len() as u32,
            union_padding_runs: union_runs.as_ptr(),
            live_intervals: live_intervals.as_ptr(),
            num_live_intervals: live_intervals.len() as u32,
            _pad0: 0,
            wiring,
            pcs,
            grinding,
        };

        let mut ctx = unsafe { UnionGpuContext::create(&ctx_cfg) }
            .expect("UnionGpuContext::create failed");
        let q_ffi: Vec<FlockF128> = q
            .iter()
            .map(|w| FlockF128 { lo: w.lo, hi: w.hi })
            .collect();
        let pub_ffi: Vec<FlockF128> = public
            .iter()
            .map(|w| FlockF128 { lo: w.lo, hi: w.hi })
            .collect();
        struct CbState<'a> {
            q: &'a [FlockF128],
            calls: usize,
            words: u64,
        }
        unsafe extern "C" fn test_q_chunk_cb(
            user_data: *mut std::ffi::c_void,
            word_offset: u64,
            word_count: u64,
            dst_pinned: *mut FlockF128,
        ) -> i32 {
            let st = unsafe { &mut *user_data.cast::<CbState<'_>>() };
            let off = word_offset as usize;
            let cnt = word_count as usize;
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_pinned, cnt) };
            dst.copy_from_slice(&st.q[off..off + cnt]);
            st.calls += 1;
            st.words += word_count;
            0
        }

        let mut cb_state = CbState {
            q: &q_ffi,
            calls: 0,
            words: 0,
        };
        let q_in = if use_chunk_cb {
            FlockQInput {
                q_host: null(),
                q_len: q_ffi.len() as u64,
                q_chunk_cb: Some(test_q_chunk_cb),
                q_cb_user_data: (&raw mut cb_state).cast(),
            }
        } else {
            FlockQInput {
                q_host: q_ffi.as_ptr(),
                q_len: q_ffi.len() as u64,
                q_chunk_cb: None,
                q_cb_user_data: null_mut(),
            }
        };

        let out = unsafe { ctx.prove(&q_in, &pub_ffi) }.expect("UnionGpuContext::prove failed");
        if use_chunk_cb {
            assert!(cb_state.calls >= 1);
            assert_eq!(cb_state.words, q_ffi.len() as u64);
        }
        let (proof, commitment) = UnionReader {
            b: out.as_bytes(),
            o: 0,
        }
        .union_proof_and_commitment();

        let lc_circuit = r1cs.csc_lincheck_circuit() as &dyn LincheckCircuit;
        let circuits = [lc_circuit, lc_circuit];
        verify_ligerito_union_circuit(
            &union,
            &circuit,
            &public,
            &circuits,
            &commitment,
            &proof,
            &params,
            &mut FsChallenger::new(UNION_DOMAIN),
        )
        .unwrap_or_else(|e| {
            panic!("Rust union verifier rejected GPU proof at m={expected_dense_m}: {e:?}")
        });
        println!(
            "GPU union proof verified at dense_m={expected_dense_m}: {} bytes, total {:.3} ms, peak_vram {:.2} MiB",
            out.as_bytes().len(),
            out.total_ns() as f64 / 1e6,
            out.peak_vram_bytes() as f64 / (1024.0 * 1024.0)
        );

        // Tamper check 1: corrupt zerocheck multilinear round
        let mut bad_zc = proof.clone();
        bad_zc.boolean.as_mut().unwrap().zerocheck.multilinear_rounds[0].0.lo ^= 1;
        assert!(
            verify_ligerito_union_circuit(
                &union,
                &circuit,
                &public,
                &circuits,
                &commitment,
                &bad_zc,
                &params,
                &mut FsChallenger::new(UNION_DOMAIN),
            )
            .is_err(),
            "verifier accepted tampered zerocheck union proof"
        );

        // Tamper check 2: corrupt wiring gather value
        let mut bad_wire = proof.clone();
        bad_wire.wiring.gather[0].hi ^= 1;
        assert!(
            verify_ligerito_union_circuit(
                &union,
                &circuit,
                &public,
                &circuits,
                &commitment,
                &bad_wire,
                &params,
                &mut FsChallenger::new(UNION_DOMAIN),
            )
            .is_err(),
            "verifier accepted tampered wiring union proof"
        );

        // Tamper check 3: corrupt public word (when L > 0)
        if with_public {
            let mut bad_pub = public.clone();
            bad_pub[0].lo ^= 1;
            assert!(
                verify_ligerito_union_circuit(
                    &union,
                    &circuit,
                    &bad_pub,
                    &circuits,
                    &commitment,
                    &proof,
                    &params,
                    &mut FsChallenger::new(UNION_DOMAIN),
                )
                .is_err(),
                "verifier accepted wrong public input on GPU union proof"
            );
        }
    }

    #[test]
    #[ignore = "needs Blackwell (sm_120) GPU and --features gpu"]
    fn gpu_union_roundtrip_m24() {
        // 92 * (700 + 600) = 119,600 <= 2^17 -> dense_m = 24
        union_roundtrip(10, vec![700, 600], 24, false, true);
    }

    #[test]
    #[ignore = "needs Blackwell (sm_120) GPU and --features gpu"]
    fn gpu_union_roundtrip_m24_chunked_cb() {
        union_roundtrip(10, vec![700, 600], 24, true, true);
    }

    #[test]
    #[ignore = "needs Blackwell (sm_120) GPU and --features gpu"]
    fn gpu_union_roundtrip_m24_no_public() {
        union_roundtrip(10, vec![700, 600], 24, false, false);
    }

    #[test]
    #[ignore = "needs Blackwell (sm_120) GPU and --features gpu"]
    fn gpu_union_roundtrip_m26() {
        // 92 * (2900 + 2200) = 469,200 <= 2^19 -> dense_m = 26
        union_roundtrip(12, vec![2900, 2200], 26, false, true);
    }

    #[test]
    #[ignore = "needs Blackwell (sm_120) GPU and --features gpu"]
    fn gpu_union_roundtrip_m30() {
        // 92 * (30000 + 20000) = 4,600,000 in (2^22, 2^23] -> dense_m = 30 (log_n = 23, initial_k = 6)
        union_roundtrip(15, vec![30000, 20000], 30, false, true);
    }
}
