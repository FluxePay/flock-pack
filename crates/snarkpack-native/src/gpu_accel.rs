//! Safe Rust wrappers over `cuda-ghash/bn254_ffi.h` for BN254 GPU acceleration
//! of `snarkpack` (`msm`, `scale`, `GIPA` fold, and batched `miller_products`).

use crate::Error;
use ark_bn254::{Fq, Fq12, Fq2, Fq6, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::AffineRepr;
use ark_ff::BigInt;
use ark_std::Zero;
use flock_cuda_ffi as _;
use rayon::prelude::*;
use std::marker::PhantomData;

pub(crate) const GPU_PAIRING_THRESHOLD: usize = 64;
pub(crate) const GPU_MSM_THRESHOLD: usize = 256;
pub(crate) const GPU_SCALE_THRESHOLD: usize = 256;
pub(crate) const GPU_FOLD_THRESHOLD: usize = 256;

const PAR_CONVERT_THRESHOLD: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254Fp {
    limbs: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254Fr {
    limbs: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254Fp2 {
    c0: Bn254Fp,
    c1: Bn254Fp,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254Fp6 {
    c0: Bn254Fp2,
    c1: Bn254Fp2,
    c2: Bn254Fp2,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254Fp12 {
    c0: Bn254Fp6,
    c1: Bn254Fp6,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254G1Affine {
    x: Bn254Fp,
    y: Bn254Fp,
    infinity: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254G1Projective {
    x: Bn254Fp,
    y: Bn254Fp,
    z: Bn254Fp,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254G2Affine {
    x: Bn254Fp2,
    y: Bn254Fp2,
    infinity: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254G2Projective {
    x: Bn254Fp2,
    y: Bn254Fp2,
    z: Bn254Fp2,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254MillerTermDesc {
    g1_idx: u32,
    g2_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bn254MillerProductDesc {
    term_offset: u32,
    term_count: u32,
}

extern "C" {
    fn bn254_cuda_abi_version() -> u32;

    fn bn254_cuda_g1_msm(
        bases: *const Bn254G1Affine,
        scalars: *const Bn254Fr,
        len: u64,
        scalars_are_mont: u32,
        out: *mut Bn254G1Projective,
    ) -> i32;

    fn bn254_cuda_g1_msm_pair(
        bases_a: *const Bn254G1Affine,
        bases_b: *const Bn254G1Affine,
        scalars: *const Bn254Fr,
        len: u64,
        scalars_are_mont: u32,
        out_a: *mut Bn254G1Projective,
        out_b: *mut Bn254G1Projective,
    ) -> i32;

    fn bn254_cuda_g2_msm(
        bases: *const Bn254G2Affine,
        scalars: *const Bn254Fr,
        len: u64,
        scalars_are_mont: u32,
        out: *mut Bn254G2Projective,
    ) -> i32;

    fn bn254_cuda_g2_msm_pair(
        bases_a: *const Bn254G2Affine,
        bases_b: *const Bn254G2Affine,
        scalars: *const Bn254Fr,
        len: u64,
        scalars_are_mont: u32,
        out_a: *mut Bn254G2Projective,
        out_b: *mut Bn254G2Projective,
    ) -> i32;

    fn bn254_cuda_g1_scale_pair(
        in_a: *const Bn254G1Affine,
        in_b: *const Bn254G1Affine,
        scalars: *const Bn254Fr,
        len: u64,
        scalars_are_mont: u32,
        out_a: *mut Bn254G1Affine,
        out_b: *mut Bn254G1Affine,
    ) -> i32;

    fn bn254_cuda_g2_scale(
        in_pts: *const Bn254G2Affine,
        scalars: *const Bn254Fr,
        len: u64,
        scalars_are_mont: u32,
        out: *mut Bn254G2Affine,
    ) -> i32;

    fn bn254_cuda_g1_fold_batch(
        lefts: *const *const Bn254G1Affine,
        rights: *const *const Bn254G1Affine,
        num_vecs: u32,
        len: u64,
        scalar: *const Bn254Fr,
        scalar_is_mont: u32,
        outs: *const *mut Bn254G1Affine,
    ) -> i32;

    fn bn254_cuda_g2_fold_batch(
        lefts: *const *const Bn254G2Affine,
        rights: *const *const Bn254G2Affine,
        num_vecs: u32,
        len: u64,
        scalar: *const Bn254Fr,
        scalar_is_mont: u32,
        outs: *const *mut Bn254G2Affine,
    ) -> i32;

    fn bn254_cuda_miller_products(
        g1_vecs: *const *const Bn254G1Affine,
        num_g1_vecs: u32,
        g2_vecs: *const *const Bn254G2Affine,
        num_g2_vecs: u32,
        len: u64,
        products: *const Bn254MillerProductDesc,
        num_products: u32,
        terms: *const Bn254MillerTermDesc,
        total_terms: u32,
        out_products: *mut Bn254Fp12,
    ) -> i32;

    fn bn254_cuda_release_workspace();
}

#[inline(always)]
fn fq_from_limbs(limbs: [u64; 4]) -> Fq {
    ark_ff::Fp(BigInt(limbs), PhantomData)
}

#[inline(always)]
fn fq2_to_ffi(a: Fq2) -> Bn254Fp2 {
    Bn254Fp2 {
        c0: Bn254Fp { limbs: (a.c0.0).0 },
        c1: Bn254Fp { limbs: (a.c1.0).0 },
    }
}

#[inline(always)]
fn fq2_from_ffi(a: Bn254Fp2) -> Fq2 {
    Fq2::new(fq_from_limbs(a.c0.limbs), fq_from_limbs(a.c1.limbs))
}

#[inline(always)]
fn g1_to_ffi(p: &G1Affine) -> Bn254G1Affine {
    if p.infinity {
        Bn254G1Affine {
            x: Bn254Fp { limbs: [0; 4] },
            y: Bn254Fp { limbs: [0; 4] },
            infinity: 1,
            _pad0: 0,
        }
    } else {
        Bn254G1Affine {
            x: Bn254Fp { limbs: (p.x.0).0 },
            y: Bn254Fp { limbs: (p.y.0).0 },
            infinity: 0,
            _pad0: 0,
        }
    }
}

#[inline(always)]
fn g1_from_ffi(p: &Bn254G1Affine) -> G1Affine {
    if p.infinity != 0 {
        G1Affine::zero()
    } else {
        G1Affine::new_unchecked(fq_from_limbs(p.x.limbs), fq_from_limbs(p.y.limbs))
    }
}

#[inline(always)]
fn g1_proj_from_ffi(p: &Bn254G1Projective) -> G1Projective {
    G1Projective::new_unchecked(
        fq_from_limbs(p.x.limbs),
        fq_from_limbs(p.y.limbs),
        fq_from_limbs(p.z.limbs),
    )
}

#[inline(always)]
fn g2_to_ffi(p: &G2Affine) -> Bn254G2Affine {
    if p.infinity {
        Bn254G2Affine {
            x: Bn254Fp2::default(),
            y: Bn254Fp2::default(),
            infinity: 1,
            _pad0: 0,
        }
    } else {
        Bn254G2Affine {
            x: fq2_to_ffi(p.x),
            y: fq2_to_ffi(p.y),
            infinity: 0,
            _pad0: 0,
        }
    }
}

#[inline(always)]
fn g2_from_ffi(p: &Bn254G2Affine) -> G2Affine {
    if p.infinity != 0 {
        G2Affine::zero()
    } else {
        G2Affine::new_unchecked(fq2_from_ffi(p.x), fq2_from_ffi(p.y))
    }
}

#[inline(always)]
fn g2_proj_from_ffi(p: &Bn254G2Projective) -> G2Projective {
    G2Projective::new_unchecked(
        fq2_from_ffi(p.x),
        fq2_from_ffi(p.y),
        fq2_from_ffi(p.z),
    )
}

#[inline(always)]
fn fr_to_ffi_mont(s: &Fr) -> Bn254Fr {
    Bn254Fr { limbs: (s.0).0 }
}

#[inline(always)]
fn fq12_from_ffi(f: &Bn254Fp12) -> Fq12 {
    Fq12::new(
        Fq6::new(
            fq2_from_ffi(f.c0.c0),
            fq2_from_ffi(f.c0.c1),
            fq2_from_ffi(f.c0.c2),
        ),
        Fq6::new(
            fq2_from_ffi(f.c1.c0),
            fq2_from_ffi(f.c1.c1),
            fq2_from_ffi(f.c1.c2),
        ),
    )
}

fn convert_g1_slice(pts: &[G1Affine]) -> Vec<Bn254G1Affine> {
    if pts.len() >= PAR_CONVERT_THRESHOLD {
        pts.par_iter().map(g1_to_ffi).collect()
    } else {
        pts.iter().map(g1_to_ffi).collect()
    }
}

fn convert_g1_back(pts: &[Bn254G1Affine]) -> Vec<G1Affine> {
    if pts.len() >= PAR_CONVERT_THRESHOLD {
        pts.par_iter().map(g1_from_ffi).collect()
    } else {
        pts.iter().map(g1_from_ffi).collect()
    }
}

fn convert_g2_slice(pts: &[G2Affine]) -> Vec<Bn254G2Affine> {
    if pts.len() >= PAR_CONVERT_THRESHOLD {
        pts.par_iter().map(g2_to_ffi).collect()
    } else {
        pts.iter().map(g2_to_ffi).collect()
    }
}

fn convert_g2_back(pts: &[Bn254G2Affine]) -> Vec<G2Affine> {
    if pts.len() >= PAR_CONVERT_THRESHOLD {
        pts.par_iter().map(g2_from_ffi).collect()
    } else {
        pts.iter().map(g2_from_ffi).collect()
    }
}

fn convert_fr_slice(scalars: &[Fr]) -> Vec<Bn254Fr> {
    if scalars.len() >= PAR_CONVERT_THRESHOLD {
        scalars.par_iter().map(fr_to_ffi_mont).collect()
    } else {
        scalars.iter().map(fr_to_ffi_mont).collect()
    }
}

#[inline(always)]
fn check_ffi(rc: i32) -> Result<(), Error> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::InvalidPairing)
    }
}

pub(crate) struct WorkspaceGuard(pub(crate) bool);

impl Drop for WorkspaceGuard {
    fn drop(&mut self) {
        if self.0 {
            release_workspace();
        }
    }
}

pub(crate) fn release_workspace() {
    let _ = flock_cuda_ffi::gpu::device_count();
    unsafe {
        let _ = bn254_cuda_abi_version();
        bn254_cuda_release_workspace();
    }
}

pub(crate) fn msm_g1(bases: &[G1Affine], scalars: &[Fr]) -> Result<G1Projective, Error> {
    let n = bases.len().min(scalars.len());
    if n == 0 {
        return Ok(G1Projective::zero());
    }
    let ffi_bases = convert_g1_slice(&bases[..n]);
    let ffi_scalars = convert_fr_slice(&scalars[..n]);
    let mut out = Bn254G1Projective::default();
    let rc = unsafe {
        bn254_cuda_g1_msm(
            ffi_bases.as_ptr(),
            ffi_scalars.as_ptr(),
            n as u64,
            1,
            &mut out,
        )
    };
    check_ffi(rc)?;
    Ok(g1_proj_from_ffi(&out))
}

pub(crate) fn msm_g1_pair(
    bases_a: &[G1Affine],
    bases_b: &[G1Affine],
    scalars: &[Fr],
) -> Result<(G1Projective, G1Projective), Error> {
    let n = bases_a.len().min(bases_b.len()).min(scalars.len());
    if n == 0 {
        return Ok((G1Projective::zero(), G1Projective::zero()));
    }
    let (ffi_a, (ffi_b, ffi_s)) = rayon::join(
        || convert_g1_slice(&bases_a[..n]),
        || {
            rayon::join(
                || convert_g1_slice(&bases_b[..n]),
                || convert_fr_slice(&scalars[..n]),
            )
        },
    );
    let mut out_a = Bn254G1Projective::default();
    let mut out_b = Bn254G1Projective::default();
    let rc = unsafe {
        bn254_cuda_g1_msm_pair(
            ffi_a.as_ptr(),
            ffi_b.as_ptr(),
            ffi_s.as_ptr(),
            n as u64,
            1,
            &mut out_a,
            &mut out_b,
        )
    };
    check_ffi(rc)?;
    Ok((g1_proj_from_ffi(&out_a), g1_proj_from_ffi(&out_b)))
}

pub(crate) fn msm_g2(bases: &[G2Affine], scalars: &[Fr]) -> Result<G2Projective, Error> {
    let n = bases.len().min(scalars.len());
    if n == 0 {
        return Ok(G2Projective::zero());
    }
    let (ffi_bases, ffi_scalars) = rayon::join(
        || convert_g2_slice(&bases[..n]),
        || convert_fr_slice(&scalars[..n]),
    );
    let mut out = Bn254G2Projective::default();
    let rc = unsafe {
        bn254_cuda_g2_msm(
            ffi_bases.as_ptr(),
            ffi_scalars.as_ptr(),
            n as u64,
            1,
            &mut out,
        )
    };
    check_ffi(rc)?;
    Ok(g2_proj_from_ffi(&out))
}

pub(crate) fn msm_g2_pair(
    bases_a: &[G2Affine],
    bases_b: &[G2Affine],
    scalars: &[Fr],
) -> Result<(G2Projective, G2Projective), Error> {
    let n = bases_a.len().min(bases_b.len()).min(scalars.len());
    if n == 0 {
        return Ok((G2Projective::zero(), G2Projective::zero()));
    }
    let (ffi_a, (ffi_b, ffi_s)) = rayon::join(
        || convert_g2_slice(&bases_a[..n]),
        || {
            rayon::join(
                || convert_g2_slice(&bases_b[..n]),
                || convert_fr_slice(&scalars[..n]),
            )
        },
    );
    let mut out_a = Bn254G2Projective::default();
    let mut out_b = Bn254G2Projective::default();
    let rc = unsafe {
        bn254_cuda_g2_msm_pair(
            ffi_a.as_ptr(),
            ffi_b.as_ptr(),
            ffi_s.as_ptr(),
            n as u64,
            1,
            &mut out_a,
            &mut out_b,
        )
    };
    check_ffi(rc)?;
    Ok((g2_proj_from_ffi(&out_a), g2_proj_from_ffi(&out_b)))
}

pub(crate) fn scale_g1_pair(
    a: &[G1Affine],
    b: &[G1Affine],
    scalars: &[Fr],
) -> Result<(Vec<G1Affine>, Vec<G1Affine>), Error> {
    let len = a.len();
    if len != b.len() || len != scalars.len() {
        return Err(Error::InvalidKeyLength);
    }
    if len == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let (ffi_a, (ffi_b, ffi_s)) = rayon::join(
        || convert_g1_slice(a),
        || rayon::join(|| convert_g1_slice(b), || convert_fr_slice(scalars)),
    );
    let mut out_a = vec![Bn254G1Affine::default(); len];
    let mut out_b = vec![Bn254G1Affine::default(); len];
    let rc = unsafe {
        bn254_cuda_g1_scale_pair(
            ffi_a.as_ptr(),
            ffi_b.as_ptr(),
            ffi_s.as_ptr(),
            len as u64,
            1,
            out_a.as_mut_ptr(),
            out_b.as_mut_ptr(),
        )
    };
    check_ffi(rc)?;
    Ok(rayon::join(
        || convert_g1_back(&out_a),
        || convert_g1_back(&out_b),
    ))
}

pub(crate) fn scale_g2(points: &[G2Affine], scalars: &[Fr]) -> Result<Vec<G2Affine>, Error> {
    let len = points.len();
    if len != scalars.len() {
        return Err(Error::InvalidKeyLength);
    }
    if len == 0 {
        return Ok(Vec::new());
    }
    let (ffi_in, ffi_s) = rayon::join(|| convert_g2_slice(points), || convert_fr_slice(scalars));
    let mut ffi_out = vec![Bn254G2Affine::default(); len];
    let rc = unsafe {
        bn254_cuda_g2_scale(
            ffi_in.as_ptr(),
            ffi_s.as_ptr(),
            len as u64,
            1,
            ffi_out.as_mut_ptr(),
        )
    };
    check_ffi(rc)?;
    Ok(convert_g2_back(&ffi_out))
}

pub(crate) fn fold_g1_batch(
    lefts: &[&[G1Affine]],
    rights: &[&[G1Affine]],
    scalar: &Fr,
) -> Result<Vec<Vec<G1Affine>>, Error> {
    let num_vecs = lefts.len();
    if num_vecs != rights.len() {
        return Err(Error::InvalidIPVectorLength);
    }
    if num_vecs == 0 {
        return Ok(Vec::new());
    }
    let len = lefts[0].len();
    if lefts.iter().any(|v| v.len() != len) || rights.iter().any(|v| v.len() != len) {
        return Err(Error::InvalidIPVectorLength);
    }
    if len == 0 {
        return Ok(vec![Vec::new(); num_vecs]);
    }

    let ffi_lefts: Vec<Vec<Bn254G1Affine>> = lefts.iter().map(|s| convert_g1_slice(s)).collect();
    let ffi_rights: Vec<Vec<Bn254G1Affine>> = rights.iter().map(|s| convert_g1_slice(s)).collect();
    let mut ffi_outs: Vec<Vec<Bn254G1Affine>> = (0..num_vecs)
        .map(|_| vec![Bn254G1Affine::default(); len])
        .collect();

    let l_ptrs: Vec<*const Bn254G1Affine> = ffi_lefts.iter().map(|v| v.as_ptr()).collect();
    let r_ptrs: Vec<*const Bn254G1Affine> = ffi_rights.iter().map(|v| v.as_ptr()).collect();
    let mut o_ptrs: Vec<*mut Bn254G1Affine> = ffi_outs.iter_mut().map(|v| v.as_mut_ptr()).collect();

    let ffi_s = fr_to_ffi_mont(scalar);
    let rc = unsafe {
        bn254_cuda_g1_fold_batch(
            l_ptrs.as_ptr(),
            r_ptrs.as_ptr(),
            num_vecs as u32,
            len as u64,
            &ffi_s,
            1,
            o_ptrs.as_mut_ptr(),
        )
    };
    check_ffi(rc)?;
    Ok(ffi_outs.iter().map(|v| convert_g1_back(v)).collect())
}

pub(crate) fn fold_g2_batch(
    lefts: &[&[G2Affine]],
    rights: &[&[G2Affine]],
    scalar: &Fr,
) -> Result<Vec<Vec<G2Affine>>, Error> {
    let num_vecs = lefts.len();
    if num_vecs != rights.len() {
        return Err(Error::InvalidIPVectorLength);
    }
    if num_vecs == 0 {
        return Ok(Vec::new());
    }
    let len = lefts[0].len();
    if lefts.iter().any(|v| v.len() != len) || rights.iter().any(|v| v.len() != len) {
        return Err(Error::InvalidIPVectorLength);
    }
    if len == 0 {
        return Ok(vec![Vec::new(); num_vecs]);
    }

    let ffi_lefts: Vec<Vec<Bn254G2Affine>> = lefts.iter().map(|s| convert_g2_slice(s)).collect();
    let ffi_rights: Vec<Vec<Bn254G2Affine>> = rights.iter().map(|s| convert_g2_slice(s)).collect();
    let mut ffi_outs: Vec<Vec<Bn254G2Affine>> = (0..num_vecs)
        .map(|_| vec![Bn254G2Affine::default(); len])
        .collect();

    let l_ptrs: Vec<*const Bn254G2Affine> = ffi_lefts.iter().map(|v| v.as_ptr()).collect();
    let r_ptrs: Vec<*const Bn254G2Affine> = ffi_rights.iter().map(|v| v.as_ptr()).collect();
    let mut o_ptrs: Vec<*mut Bn254G2Affine> = ffi_outs.iter_mut().map(|v| v.as_mut_ptr()).collect();

    let ffi_s = fr_to_ffi_mont(scalar);
    let rc = unsafe {
        bn254_cuda_g2_fold_batch(
            l_ptrs.as_ptr(),
            r_ptrs.as_ptr(),
            num_vecs as u32,
            len as u64,
            &ffi_s,
            1,
            o_ptrs.as_mut_ptr(),
        )
    };
    check_ffi(rc)?;
    Ok(ffi_outs.iter().map(|v| convert_g2_back(v)).collect())
}

pub(crate) fn miller_products_bn254(
    g2: &[&[G2Affine]],
    products: &[&[(&[G1Affine], usize)]],
) -> Result<Vec<Fq12>, Error> {
    let len = g2.first().map_or(0, |v| v.len());
    if g2.iter().any(|v| v.len() != len)
        || products
            .iter()
            .flat_map(|terms| terms.iter())
            .any(|(g1, j)| g1.len() != len || *j >= g2.len())
    {
        return Err(Error::InvalidIPVectorLength);
    }
    if len == 0 || products.is_empty() {
        return Ok(vec![Fq12::from(1u64); products.len()]);
    }

    let mut unique_g1: Vec<&[G1Affine]> = Vec::new();
    let mut prod_descs: Vec<Bn254MillerProductDesc> = Vec::with_capacity(products.len());
    let mut term_descs: Vec<Bn254MillerTermDesc> = Vec::new();

    for terms in products {
        let term_offset = term_descs.len() as u32;
        for &(g1_slice, g2_idx) in *terms {
            let g1_u = unique_g1
                .iter()
                .position(|s| std::ptr::eq(s.as_ptr(), g1_slice.as_ptr()))
                .unwrap_or_else(|| {
                    let id = unique_g1.len();
                    unique_g1.push(g1_slice);
                    id
                });
            term_descs.push(Bn254MillerTermDesc {
                g1_idx: g1_u as u32,
                g2_idx: g2_idx as u32,
            });
        }
        prod_descs.push(Bn254MillerProductDesc {
            term_offset,
            term_count: terms.len() as u32,
        });
    }

    let (ffi_g1_vecs, ffi_g2_vecs): (Vec<Vec<Bn254G1Affine>>, Vec<Vec<Bn254G2Affine>>) = rayon::join(
        || unique_g1.par_iter().map(|s| convert_g1_slice(s)).collect(),
        || g2.par_iter().map(|s| convert_g2_slice(s)).collect(),
    );

    let g1_ptrs: Vec<*const Bn254G1Affine> = ffi_g1_vecs.iter().map(|v| v.as_ptr()).collect();
    let g2_ptrs: Vec<*const Bn254G2Affine> = ffi_g2_vecs.iter().map(|v| v.as_ptr()).collect();
    let mut ffi_out = vec![Bn254Fp12::default(); products.len()];

    let rc = unsafe {
        bn254_cuda_miller_products(
            g1_ptrs.as_ptr(),
            g1_ptrs.len() as u32,
            g2_ptrs.as_ptr(),
            g2_ptrs.len() as u32,
            len as u64,
            prod_descs.as_ptr(),
            prod_descs.len() as u32,
            term_descs.as_ptr(),
            term_descs.len() as u32,
            ffi_out.as_mut_ptr(),
        )
    };
    check_ffi(rc)?;
    Ok(ffi_out.iter().map(fq12_from_ffi).collect())
}
