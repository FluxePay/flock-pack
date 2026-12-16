//! Builds the CUDA prover static library when the `gpu` feature is enabled.
//!
//! Without `--features gpu` this script is a complete no-op, so the workspace
//! builds cleanly on machines without nvcc. With it, existing CUDA translation
//! units in `cuda-ghash/` are compiled for `sm_120` (the inline-PTX `clmad`
//! kernels are Blackwell-only): standalone `bn254_*.cu` TUs are compiled with
//! `-c` (no `-rdc=true`, enabling full inlining and eliminating cross-TU ABI
//! overhead), while cross-TU union prover TUs use `-rdc=true` (`nvcc -dc`) +
//! `nvcc -dlink`, and all objects are archived into `libflock_cuda_prover.a`.

use std::{
    env::{var, var_os},
    fs::{read_dir, remove_file},
    path::PathBuf,
    process::Command,
};

/// Candidate CUDA translation units in `cuda-ghash/`.
/// Only files present on disk are compiled; M2/M3/M5 append or materialize
/// their `.cu` files directly from this list.
const CUDA_TRANSLATION_UNITS: &[&str] = &[
    "prove_ffi.cu",
    "fast_affine_pcs.cu",
    "union_prove_ffi.cu",
    "bn254_msm_pairing.cu",
];

fn main() {
    if var_os("CARGO_FEATURE_GPU").is_none() {
        return;
    }

    let manifest = PathBuf::from(var("CARGO_MANIFEST_DIR").unwrap());
    let repo = manifest.parent().unwrap().parent().unwrap();
    let cuda_dir = repo.join("cuda-ghash");
    let out_dir = PathBuf::from(var("OUT_DIR").unwrap());
    let lib = out_dir.join("libflock_cuda_prover.a");

    // Track all candidate TUs (including ones added in later milestones) and
    // all headers in cuda-ghash/.
    for tu in CUDA_TRANSLATION_UNITS {
        println!("cargo:rerun-if-changed={}", cuda_dir.join(tu).display());
    }
    for entry in read_dir(&cuda_dir).unwrap().flatten() {
        let p = entry.path();
        if p.extension()
            .is_some_and(|e| e == "cuh" || e == "hpp" || e == "h")
        {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=AR");

    let existing_tus: Vec<&str> = CUDA_TRANSLATION_UNITS
        .iter()
        .copied()
        .filter(|tu| cuda_dir.join(tu).is_file())
        .collect();
    assert!(
        !existing_tus.is_empty(),
        "no CUDA translation units found in {}",
        cuda_dir.display()
    );

    let nvcc = var("NVCC").unwrap_or_else(|_| {
        for cand in ["/usr/local/cuda/bin/nvcc", "nvcc"] {
            if Command::new(cand).arg("--version").output().is_ok() {
                return cand.to_string();
            }
        }
        panic!("nvcc not found: set NVCC or install CUDA at /usr/local/cuda")
    });
    let ar = var("AR").unwrap_or_else(|_| "ar".to_string());

    // Compute latest mtime of headers relevant to each TU so incremental rebuilds
    // skip unchanged `.o` files, and compile dirty TUs in parallel across CPU cores.
    let mut latest_bn254_hdr = std::time::UNIX_EPOCH;
    let mut latest_union_hdr = std::time::UNIX_EPOCH;
    for entry in read_dir(&cuda_dir).unwrap().flatten() {
        let p = entry.path();
        if p.extension()
            .is_some_and(|e| e == "cuh" || e == "hpp" || e == "h")
        {
            if let Ok(mt) = p.metadata().and_then(|m| m.modified()) {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if name.starts_with("bn254_") {
                    if mt > latest_bn254_hdr {
                        latest_bn254_hdr = mt;
                    }
                } else if mt > latest_union_hdr {
                    latest_union_hdr = mt;
                }
            }
        }
    }

    let build_rs_mtime = manifest
        .join("build.rs")
        .metadata()
        .and_then(|m| m.modified())
        .unwrap_or(std::time::UNIX_EPOCH);

    let objs: Vec<(bool, PathBuf)> = std::thread::scope(|scope| {
        let handles: Vec<_> = existing_tus
            .iter()
            .map(|&tu| {
                let src = cuda_dir.join(tu);
                let stem = src.file_stem().unwrap().to_str().unwrap().to_string();
                let obj = out_dir.join(format!("{stem}.o"));
                let nvcc = nvcc.clone();
                let is_standalone = tu.starts_with("bn254_");
                let hdr_mtime = if is_standalone {
                    latest_bn254_hdr
                } else {
                    latest_union_hdr
                };
                scope.spawn(move || {
                    let src_mtime = src
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(std::time::SystemTime::now());
                    let needed_mtime = src_mtime.max(hdr_mtime).max(build_rs_mtime);
                    let up_to_date = obj
                        .metadata()
                        .and_then(|m| m.modified())
                        .is_ok_and(|om| om >= needed_mtime);
                    if !up_to_date {
                        let xcomp = if cfg!(target_arch = "x86_64") {
                            "-fPIC,-mpclmul"
                        } else {
                            "-fPIC"
                        };
                        let mut cmd = Command::new(&nvcc);
                        cmd.args(["-O3", "-std=c++17", "-lineinfo"])
                            .args(["-gencode", "arch=compute_120,code=sm_120"])
                            .args(["-Xcompiler", xcomp]);
                        if is_standalone {
                            cmd.arg("-c");
                        } else {
                            cmd.arg("-rdc=true").arg("-dc");
                        }
                        let status = cmd
                            .arg(&src)
                            .arg("-o")
                            .arg(&obj)
                            .status()
                            .expect("failed to spawn nvcc");
                        assert!(status.success(), "nvcc failed on {}", src.display());
                    }
                    (is_standalone, obj)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("nvcc worker thread panicked"))
            .collect()
    });

    let rdc_objs: Vec<&PathBuf> = objs
        .iter()
        .filter(|(standalone, _)| !*standalone)
        .map(|(_, p)| p)
        .collect();
    let dlink_obj = out_dir.join("flock_cuda_dlink.o");
    if !rdc_objs.is_empty() {
        let mut dlink_cmd = Command::new(&nvcc);
        dlink_cmd
            .args(["-gencode", "arch=compute_120,code=sm_120"])
            .args(["-Xcompiler", "-fPIC"])
            .arg("-dlink");
        for obj in &rdc_objs {
            dlink_cmd.arg(obj);
        }
        dlink_cmd.arg("-o").arg(&dlink_obj);
        let dlink_status = dlink_cmd.status().expect("failed to spawn nvcc -dlink");
        assert!(dlink_status.success(), "nvcc -dlink failed");
    }

    let _ = remove_file(&lib);
    let mut ar_cmd = Command::new(&ar);
    ar_cmd.arg("rcs").arg(&lib);
    for (_, obj) in &objs {
        ar_cmd.arg(obj);
    }
    if !rdc_objs.is_empty() {
        ar_cmd.arg(&dlink_obj);
    }
    let ar_status = ar_cmd.status().expect("failed to spawn ar");
    assert!(ar_status.success(), "ar rcs failed for {}", lib.display());

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=flock_cuda_prover");
    for dir in ["/usr/local/cuda/lib64", "/usr/local/cuda/lib64/stubs"] {
        println!("cargo:rustc-link-search=native={dir}");
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
