//! Builds the CUDA prover static library when the `gpu` feature is enabled.
//!
//! Without `--features gpu` this script is a complete no-op, so the workspace
//! builds cleanly on machines without nvcc. With it, existing CUDA translation
//! units in `cuda-ghash/` are compiled with `-rdc=true` (`nvcc -dc`) for
//! `sm_120` (the inline-PTX `clmad` kernels are Blackwell-only), device-linked
//! via `nvcc -dlink`, and archived into `libflock_cuda_prover.a`.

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

    let mut objs = Vec::with_capacity(existing_tus.len());
    for tu in &existing_tus {
        let src = cuda_dir.join(tu);
        let stem = src.file_stem().unwrap().to_str().unwrap();
        let obj = out_dir.join(format!("{stem}.o"));
        let status = Command::new(&nvcc)
            .args(["-O3", "-std=c++17", "-lineinfo"])
            .args(["-gencode", "arch=compute_120,code=sm_120"])
            .arg("-rdc=true")
            .args(["-Xcompiler", "-fPIC"])
            .arg("-dc")
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("failed to spawn nvcc -dc");
        assert!(status.success(), "nvcc -dc failed on {}", src.display());
        objs.push(obj);
    }

    let dlink_obj = out_dir.join("flock_cuda_dlink.o");
    let mut dlink_cmd = Command::new(&nvcc);
    dlink_cmd
        .args(["-gencode", "arch=compute_120,code=sm_120"])
        .args(["-Xcompiler", "-fPIC"])
        .arg("-dlink");
    for obj in &objs {
        dlink_cmd.arg(obj);
    }
    dlink_cmd.arg("-o").arg(&dlink_obj);
    let dlink_status = dlink_cmd.status().expect("failed to spawn nvcc -dlink");
    assert!(dlink_status.success(), "nvcc -dlink failed");

    let _ = remove_file(&lib);
    let mut ar_cmd = Command::new(&ar);
    ar_cmd.arg("rcs").arg(&lib);
    for obj in &objs {
        ar_cmd.arg(obj);
    }
    ar_cmd.arg(&dlink_obj);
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
