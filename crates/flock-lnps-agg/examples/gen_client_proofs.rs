//! One-time generator + disk cache of N REAL, DISTINCT Milestone-1 client proofs.
//!
//! ```text
//! # generate (default N = 65,536) -> cache/client_proofs_n{N}.bin
//! cargo run --release -p flock-lnps-agg --example gen_client_proofs -- [N] [--out PATH]
//!     [--threads T] [--chunk C] [--dummy-every K]
//! # re-load an existing cache and re-verify a random sample (default 256 proofs)
//! cargo run --release -p flock-lnps-agg --example gen_client_proofs -- [N] --check [--samples S]
//! ```
//!
//! Every slot `i` uses `ClientPublicParams::from_seed([0x42; 32])` (same pp as the golden
//! fixtures) and a per-index 2-in-2-out `SpendWitness` whose note values / asset / owner_pk /
//! rho / r_cm / nk / fee / Merkle siblings / leaf directions are all derived from
//! `BLAKE3("FLXCPC-GEN-V1" || tag || i)`, so public inputs, nullifiers and proofs are pairwise
//! distinct. Every `dummy_every`-th slot (default 64, i.e. ~1/64) is
//! `(DUMMY_NOOP_PUB, prove_client_proof(SpendWitness::dummy_noop()))` with a per-index RNG seed.
//! Every generated proof is checked with `verify_client_proof` before being written.


#[cfg(all(not(feature = "mimalloc"), not(target_arch = "wasm32")))]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[path = "common/client_cache.rs"]
mod client_cache;

use client_cache::{ClientCacheWriter, default_cache_path, load_client_proofs_with_header};
use lnps_zk::{ClientPublicParams, prove_client_proof, verify_client_proof};
use lnps_ring::Fp64;
use lnps_spend_circuit::{HASH_FP_ELEMS, MERKLE_DEPTH, MerklePath, NoteWitness, SpendWitness};
use lnps_wire::{ClientPqProof, DUMMY_NOOP_PUB, PublicInputs};
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const PP_SEED: [u8; 32] = [0x42u8; 32];

fn h32(tag: &[u8], i: u64) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"FLXCPC-GEN-V1");
    h.update(tag);
    h.update(&i.to_le_bytes());
    *h.finalize().as_bytes()
}

fn h64(tag: &[u8], i: u64) -> u64 {
    u64::from_le_bytes(h32(tag, i)[0..8].try_into().unwrap())
}

fn is_dummy_index(i: u64, dummy_every: u64) -> bool {
    dummy_every != 0 && i % dummy_every == dummy_every - 1
}

/// Builds a valid, index-specific 2-in-2-out spend witness.
fn build_spend_witness(pp: &ClientPublicParams, i: u64) -> SpendWitness {
    let asset_id = 1 + (h64(b"asset", i) % 1024);
    // Input values < 2^40 so the sum never overflows 64 bits.
    let v_in0 = 1 + (h64(b"v_in0", i) & ((1u64 << 40) - 1));
    let v_in1 = 1 + (h64(b"v_in1", i) & ((1u64 << 40) - 1));
    let total = v_in0 + v_in1;
    let fee = h64(b"fee", i) % (total / 4 + 1);
    let spendable = total - fee;
    let v_out0 = h64(b"v_out0", i) % (spendable + 1);
    let v_out1 = spendable - v_out0;

    let note = |tag: &[u8], value: u64| NoteWitness {
        value,
        asset_id,
        owner_pk: h32(&[tag, b"/owner_pk"].concat(), i),
        rho: h32(&[tag, b"/rho"].concat(), i),
        r_cm: h32(&[tag, b"/r_cm"].concat(), i),
    };
    let in0 = note(b"in0", v_in0);
    let in1 = note(b"in1", v_in1);
    let out0 = note(b"out0", v_out0);
    let out1 = note(b"out1", v_out1);

    // Merkle tree: in0 lives in the left depth-31 subtree, in1 in the right one; per-level
    // siblings and leaf directions are index-specific.
    let cm0 = pp.circuit.ajtai_note_commit(&in0);
    let cm1 = pp.circuit.ajtai_note_commit(&in1);
    let mut s0 = vec![[Fp64::ZERO; HASH_FP_ELEMS]; MERKLE_DEPTH];
    let mut s1 = vec![[Fp64::ZERO; HASH_FP_ELEMS]; MERKLE_DEPTH];
    let mut d0 = [0u8; MERKLE_DEPTH];
    let mut d1 = [0u8; MERKLE_DEPTH];
    let dir_bits0 = h64(b"dir0", i);
    let dir_bits1 = h64(b"dir1", i);
    let mut cur0 = cm0;
    let mut cur1 = cm1;
    for lvl in 0..MERKLE_DEPTH - 1 {
        let sib_seed0 = h32(b"sib0", i ^ ((lvl as u64) << 40));
        let sib_seed1 = h32(b"sib1", i ^ ((lvl as u64) << 40));
        for k in 0..HASH_FP_ELEMS {
            // 16-bit limbs from the seed (well below the modulus).
            let j = (2 * k) % 32;
            s0[lvl][k] = Fp64::from_u64(u16::from_le_bytes([sib_seed0[j], sib_seed0[j + 1]]) as u64 + k as u64);
            s1[lvl][k] = Fp64::from_u64(u16::from_le_bytes([sib_seed1[j], sib_seed1[j + 1]]) as u64 + k as u64);
        }
        d0[lvl] = ((dir_bits0 >> lvl) & 1) as u8;
        d1[lvl] = ((dir_bits1 >> lvl) & 1) as u8;
        cur0 = if d0[lvl] == 0 {
            pp.circuit.ajtai_merkle_compress(&cur0, &s0[lvl])
        } else {
            pp.circuit.ajtai_merkle_compress(&s0[lvl], &cur0)
        };
        cur1 = if d1[lvl] == 0 {
            pp.circuit.ajtai_merkle_compress(&cur1, &s1[lvl])
        } else {
            pp.circuit.ajtai_merkle_compress(&s1[lvl], &cur1)
        };
    }
    let top = MERKLE_DEPTH - 1;
    s0[top] = cur1;
    s1[top] = cur0;
    d0[top] = 0;
    d1[top] = 1;

    SpendWitness {
        in_notes: [in0, in1],
        out_notes: [out0, out1],
        nk: [h32(b"nk0", i), h32(b"nk1", i)],
        merkle_paths: [
            MerklePath {
                siblings: s0,
                dir_bits: d0,
            },
            MerklePath {
                siblings: s1,
                dir_bits: d1,
            },
        ],
        fee,
    }
}

struct Timers {
    witness_ns: AtomicU64,
    prove_ns: AtomicU64,
    verify_ns: AtomicU64,
}

fn gen_one(
    pp: &ClientPublicParams,
    i: u64,
    dummy_every: u64,
    t: &Timers,
) -> (PublicInputs, ClientPqProof) {
    let rng_seed = h32(b"prove-rng", i);
    let t0 = Instant::now();
    let (pub_in, wit) = if is_dummy_index(i, dummy_every) {
        (DUMMY_NOOP_PUB, SpendWitness::dummy_noop())
    } else {
        let wit = build_spend_witness(pp, i);
        let (pub_in, _digests) = wit
            .compute_public_inputs(&pp.circuit)
            .unwrap_or_else(|e| panic!("slot {i}: compute_public_inputs: {e:?}"));
        (pub_in, wit)
    };
    let t1 = Instant::now();
    let proof = prove_client_proof(pp, &pub_in, &wit, &rng_seed)
        .unwrap_or_else(|e| panic!("slot {i}: prove_client_proof: {e:?}"));
    let t2 = Instant::now();
    verify_client_proof(&pub_in, &proof, pp)
        .unwrap_or_else(|e| panic!("slot {i}: verify_client_proof: {e:?}"));
    let t3 = Instant::now();
    t.witness_ns.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
    t.prove_ns.fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
    t.verify_ns.fetch_add((t3 - t2).as_nanos() as u64, Ordering::Relaxed);
    (pub_in, proof)
}

struct Args {
    n: usize,
    out: Option<PathBuf>,
    check: bool,
    samples: usize,
    chunk: usize,
    dummy_every: u64,
    threads: Option<usize>,
}

fn parse_args() -> Args {
    let mut a = Args {
        n: 65_536,
        out: None,
        check: false,
        samples: 256,
        chunk: 2048,
        dummy_every: 64,
        threads: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--check" => a.check = true,
            "--out" => a.out = Some(PathBuf::from(it.next().expect("--out PATH"))),
            "--samples" => a.samples = it.next().expect("--samples S").parse().unwrap(),
            "--chunk" => a.chunk = it.next().expect("--chunk C").parse().unwrap(),
            "--dummy-every" => a.dummy_every = it.next().expect("--dummy-every K").parse().unwrap(),
            "--threads" => a.threads = Some(it.next().expect("--threads T").parse().unwrap()),
            "--n" => a.n = it.next().expect("--n N").parse().unwrap(),
            s if !s.starts_with("--") => a.n = s.parse().expect("N must be an integer"),
            other => panic!("unknown argument {other}"),
        }
    }
    a
}

fn run_generate(args: &Args, pp: &ClientPublicParams, path: &PathBuf) {
    let n = args.n as u64;
    let timers = Timers {
        witness_ns: AtomicU64::new(0),
        prove_ns: AtomicU64::new(0),
        verify_ns: AtomicU64::new(0),
    };
    let mut writer = ClientCacheWriter::create(path, PP_SEED).expect("create cache file");
    let t_all = Instant::now();
    let mut done = 0u64;
    let mut start = 0u64;
    while start < n {
        let end = (start + args.chunk as u64).min(n);
        let chunk: Vec<(PublicInputs, ClientPqProof)> = (start..end)
            .into_par_iter()
            .map(|i| gen_one(pp, i, args.dummy_every, &timers))
            .collect();
        for (p, q) in &chunk {
            writer.push(p, q).expect("write record");
        }
        done += chunk.len() as u64;
        start = end;
        let el = t_all.elapsed().as_secs_f64();
        let eta = el / done as f64 * (n - done) as f64;
        println!(
            "[gen] {done}/{n}  elapsed {el:.1}s  wall/proof {:.2} ms  prove(cpu)/proof {:.1} ms  verify(cpu)/proof {:.1} ms  ETA {eta:.0}s",
            el * 1e3 / done as f64,
            timers.prove_ns.load(Ordering::Relaxed) as f64 / 1e6 / done as f64,
            timers.verify_ns.load(Ordering::Relaxed) as f64 / 1e6 / done as f64,
        );
    }
    let hdr = writer.finish().expect("finalize cache");
    let total = t_all.elapsed().as_secs_f64();
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    println!("=== gen_client_proofs DONE ===");
    println!("path            : {}", path.display());
    println!("n               : {} (real {}, dummy_noop {})", hdr.n, hdr.n - hdr.num_dummy, hdr.num_dummy);
    println!("threads         : {}", rayon::current_num_threads());
    println!("total wall      : {total:.2} s");
    println!("wall per proof  : {:.3} ms (amortized over all threads)", total * 1e3 / n as f64);
    println!(
        "cpu per proof   : witness {:.2} ms, prove {:.2} ms, verify {:.2} ms (per-thread time)",
        timers.witness_ns.load(Ordering::Relaxed) as f64 / 1e6 / n as f64,
        timers.prove_ns.load(Ordering::Relaxed) as f64 / 1e6 / n as f64,
        timers.verify_ns.load(Ordering::Relaxed) as f64 / 1e6 / n as f64,
    );
    println!("file size       : {size} B ({:.3} MiB, {:.1} B/record)", size as f64 / (1 << 20) as f64, size as f64 / n as f64);
}

fn run_check(args: &Args, pp: &ClientPublicParams, path: &PathBuf) {
    let t0 = Instant::now();
    let (hdr, proofs) = load_client_proofs_with_header(path).expect("load cache");
    let t_load = t0.elapsed().as_secs_f64();
    assert_eq!(hdr.pp_seed, PP_SEED, "cache pp_seed mismatch");
    assert_eq!(hdr.n as usize, proofs.len());
    assert_eq!(proofs.len(), args.n, "cache N != requested N");
    let num_dummy = proofs.iter().filter(|(p, _)| *p == DUMMY_NOOP_PUB).count();
    assert_eq!(num_dummy as u64, hdr.num_dummy);
    println!(
        "[check] loaded {} records ({} real, {num_dummy} dummy_noop) in {t_load:.2}s",
        proofs.len(),
        proofs.len() - num_dummy
    );

    // Distinctness: real public inputs, nullifiers and all proof digest bytes pairwise distinct.
    let mut pubs = HashSet::new();
    let mut nfs = HashSet::new();
    let mut prf = HashSet::new();
    for (p, q) in &proofs {
        if *p != DUMMY_NOOP_PUB {
            assert!(pubs.insert(p.to_bytes().to_vec()), "duplicate PublicInputs");
            assert!(nfs.insert(p.nullifier_0), "duplicate nullifier");
            assert!(nfs.insert(p.nullifier_1), "duplicate nullifier");
        }
        assert!(prf.insert(q.digests_bytes.to_vec()), "duplicate proof digests_bytes");
    }
    println!("[check] distinctness OK: {} real pubs, {} nullifiers, {} proofs", pubs.len(), nfs.len(), prf.len());

    // Random sample (seeded from wall clock, printed for reproducibility) + always first/last.
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    let k = args.samples.min(proofs.len());
    let mut idxs: Vec<usize> = (0..k as u64)
        .map(|j| (h64(&seed.to_le_bytes(), j) % proofs.len() as u64) as usize)
        .collect();
    idxs.push(0);
    idxs.push(proofs.len() - 1);
    idxs.sort_unstable();
    idxs.dedup();
    let t1 = Instant::now();
    let bad: Vec<usize> = idxs
        .par_iter()
        .copied()
        .filter(|&i| verify_client_proof(&proofs[i].0, &proofs[i].1, pp).is_err())
        .collect();
    println!(
        "[check] re-verified {} sampled proofs (sample seed {seed}) in {:.2}s: {} failures",
        idxs.len(),
        t1.elapsed().as_secs_f64(),
        bad.len()
    );
    assert!(bad.is_empty(), "verify_client_proof failed at {bad:?}");
    println!("[check] OK");
}

fn main() {
    let args = parse_args();
    if let Some(t) = args.threads {
        rayon::ThreadPoolBuilder::new().num_threads(t).build_global().unwrap();
    }
    let path = args.out.clone().unwrap_or_else(|| default_cache_path(args.n));
    let t_pp = Instant::now();
    let pp = ClientPublicParams::from_seed(PP_SEED);
    println!(
        "pp ready in {:.2}s; N = {}, threads = {}, path = {}",
        t_pp.elapsed().as_secs_f64(),
        args.n,
        rayon::current_num_threads(),
        path.display()
    );
    if args.check {
        run_check(&args, &pp, &path);
    } else {
        run_generate(&args, &pp, &path);
    }
}
