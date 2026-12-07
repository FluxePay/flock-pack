use ark_bn254::{Fq, Fq12, Fq12Config, Fq2, Fq6, Fq6Config, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ff::{
    fields::{fp12_2over3over2::Fp12Config, fp6_3over2::Fp6Config},
    Field, One, Zero,
};
use std::any::{Any, TypeId};

pub(crate) mod glv;
pub(crate) mod gt;
pub(crate) mod msm;
pub(crate) mod pairing;

/// Safely casts a slice `&[A]` to `&[B]` when `A` and `B` are the same concrete type.
#[inline(always)]
pub(crate) fn cast_slice<A: 'static, B: 'static>(s: &[A]) -> Option<&[B]> {
    if TypeId::of::<A>() == TypeId::of::<B>() {
        // SAFETY: `TypeId` equality guarantees `A` and `B` are the exact same concrete type.
        Some(unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<B>(), s.len()) })
    } else {
        None
    }
}

/// Safely casts a `Vec<A>` to `Vec<B>` when `A` and `B` are the same concrete type.
#[inline(always)]
pub(crate) fn cast_vec<A: 'static, B: 'static>(v: Vec<A>) -> Option<Vec<B>> {
    let boxed: Box<dyn Any> = Box::new(v);
    boxed.downcast::<Vec<B>>().ok().map(|b| *b)
}

/// Safely casts a reference `&A` to `&B` when `A` and `B` are the same concrete type.
#[inline(always)]
pub(crate) fn cast_ref<A: 'static, B: 'static>(r: &A) -> Option<&B> {
    (r as &dyn Any).downcast_ref::<B>()
}

/// Karatsuba `Fq2` multiplication using 3 `Fq` multiplications so every product
/// dispatches to `ark-ff/asm` BMI2+ADX CIOS assembly instead of `ark-ff 0.4`'s
/// pure-Rust 4-mul `sum_of_products`.
#[inline(always)]
pub(crate) fn fq2_mul(a: Fq2, b: Fq2) -> Fq2 {
    let v0 = a.c0 * b.c0;
    let v1 = a.c1 * b.c1;
    let c1 = (a.c0 + a.c1) * (b.c0 + b.c1) - v0 - v1;
    Fq2::new(v0 - v1, c1)
}

/// Karatsuba `Fq6` multiplication using 6 `fq2_mul` calls.
#[inline(always)]
pub(crate) fn fq6_mul(a: &Fq6, b: &Fq6) -> Fq6 {
    let v0 = fq2_mul(a.c0, b.c0);
    let v1 = fq2_mul(a.c1, b.c1);
    let v2 = fq2_mul(a.c2, b.c2);

    let mut c0 = fq2_mul(a.c1 + a.c2, b.c1 + b.c2) - v1 - v2;
    Fq6Config::mul_fp2_by_nonresidue_in_place(&mut c0);
    c0 += v0;

    let mut v2_nr = v2;
    Fq6Config::mul_fp2_by_nonresidue_in_place(&mut v2_nr);
    let c1 = fq2_mul(a.c0 + a.c1, b.c0 + b.c1) - v0 - v1 + v2_nr;
    let c2 = fq2_mul(a.c0 + a.c2, b.c0 + b.c2) - v0 + v1 - v2;

    Fq6::new(c0, c1, c2)
}

/// Complex `Fq12` squaring using 2 `fq6_mul` calls (12 `fq2_mul` calls).
#[inline(always)]
pub(crate) fn fq12_square_in_place(f: &mut Fq12) {
    let ab = fq6_mul(&f.c0, &f.c1);
    let mut c1_nr = f.c1;
    Fq12Config::mul_fp6_by_nonresidue_in_place(&mut c1_nr);
    let mut c0 = fq6_mul(&(f.c0 + f.c1), &(f.c0 + c1_nr)) - ab;
    let mut ab_nr = ab;
    Fq12Config::mul_fp6_by_nonresidue_in_place(&mut ab_nr);
    c0 -= ab_nr;
    f.c0 = c0;
    f.c1 = ab.double();
}

/// Karatsuba `Fq12` multiplication using 3 `fq6_mul` calls (18 `fq2_mul` calls).
#[inline(always)]
pub(crate) fn fq12_mul(a: &Fq12, b: &Fq12) -> Fq12 {
    let v0 = fq6_mul(&a.c0, &b.c0);
    let v1 = fq6_mul(&a.c1, &b.c1);
    let c1 = fq6_mul(&(a.c0 + a.c1), &(b.c0 + b.c1)) - v0 - v1;
    let mut c0 = v1;
    Fq12Config::mul_fp6_by_nonresidue_in_place(&mut c0);
    c0 += v0;
    Fq12::new(c0, c1)
}

/// Fast Jacobian doubling (`dbl-2009-l`, `a = 0`) for BN254 `G1Projective`.
#[inline(always)]
pub(crate) fn g1_double_in_place(p: &mut G1Projective) {
    if p.z.is_zero() {
        return;
    }
    let a = p.x.square();
    let b = p.y.square();
    let c = b.square();
    let d = ((p.x + b).square() - a - c).double();
    let e = a.double() + a;
    let f = e.square();
    let x3 = f - d.double();
    let eight_c = c.double().double().double();
    let y3 = e * (d - x3) - eight_c;
    let z3 = (p.y * p.z).double();
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Fast Jacobian mixed addition (`madd-2007-bl`) for BN254 `G1Projective += &G1Affine`
/// using direct `Fq` asm products instead of pure-Rust `sum_of_products`.
#[inline(always)]
pub(crate) fn g1_add_mixed_in_place(p: &mut G1Projective, other: &G1Affine) {
    if other.infinity {
        return;
    }
    if p.z.is_zero() {
        p.x = other.x;
        p.y = other.y;
        p.z = Fq::one();
        return;
    }
    let z1z1 = p.z.square();
    let u2 = other.x * z1z1;
    let s2 = other.y * p.z * z1z1;
    if p.x == u2 && p.y == s2 {
        g1_double_in_place(p);
        return;
    }
    let h = u2 - p.x;
    let hh = h.square();
    let i = hh.double().double();
    let j = h * i;
    let r = (s2 - p.y).double();
    let v = p.x * i;
    let x3 = r.square() - j - v.double();
    let y3 = r * (v - x3) - p.y.double() * j;
    let z3 = (p.z + h).square() - z1z1 - hh;
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Fast Jacobian addition (`add-2007-bl`) for BN254 `G1Projective += &G1Projective`.
#[inline(always)]
pub(crate) fn g1_add_in_place(p: &mut G1Projective, other: &G1Projective) {
    if other.z.is_zero() {
        return;
    }
    if p.z.is_zero() {
        *p = *other;
        return;
    }
    let z1z1 = p.z.square();
    let z2z2 = other.z.square();
    let u1 = p.x * z2z2;
    let u2 = other.x * z1z1;
    let s1 = p.y * other.z * z2z2;
    let s2 = other.y * p.z * z1z1;
    if u1 == u2 && s1 == s2 {
        g1_double_in_place(p);
        return;
    }
    let h = u2 - u1;
    let i = h.double().square();
    let j = h * i;
    let r = (s2 - s1).double();
    let v = u1 * i;
    let x3 = r.square() - j - v.double();
    let y3 = r * (v - x3) - s1.double() * j;
    let z3 = ((p.z + other.z).square() - z1z1 - z2z2) * h;
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Fast Jacobian doubling (`dbl-2009-l`, `a = 0`) for BN254 `G2Projective` using `fq2_mul`.
#[inline(always)]
pub(crate) fn g2_double_in_place(p: &mut G2Projective) {
    if p.z.is_zero() {
        return;
    }
    let a = p.x.square();
    let b = p.y.square();
    let c = b.square();
    let d = ((p.x + b).square() - a - c).double();
    let e = a.double() + a;
    let f = e.square();
    let x3 = f - d.double();
    let eight_c = c.double().double().double();
    let y3 = fq2_mul(e, d - x3) - eight_c;
    let z3 = fq2_mul(p.y, p.z).double();
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Fast Jacobian mixed addition (`madd-2007-bl`) for BN254 `G2Projective += &G2Affine`
/// using BMI2+ADX Karatsuba `fq2_mul`.
#[inline(always)]
pub(crate) fn g2_add_mixed_in_place(p: &mut G2Projective, other: &G2Affine) {
    if other.infinity {
        return;
    }
    if p.z.is_zero() {
        p.x = other.x;
        p.y = other.y;
        p.z = Fq2::one();
        return;
    }
    let z1z1 = p.z.square();
    let u2 = fq2_mul(other.x, z1z1);
    let s2 = fq2_mul(other.y, fq2_mul(p.z, z1z1));
    if p.x == u2 && p.y == s2 {
        g2_double_in_place(p);
        return;
    }
    let h = u2 - p.x;
    let hh = h.square();
    let i = hh.double().double();
    let j = fq2_mul(h, i);
    let r = (s2 - p.y).double();
    let v = fq2_mul(p.x, i);
    let x3 = r.square() - j - v.double();
    let y3 = fq2_mul(r, v - x3) - fq2_mul(p.y.double(), j);
    let z3 = (p.z + h).square() - z1z1 - hh;
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Fast Jacobian addition (`add-2007-bl`) for BN254 `G2Projective += &G2Projective`
/// using BMI2+ADX Karatsuba `fq2_mul`.
#[inline(always)]
pub(crate) fn g2_add_in_place(p: &mut G2Projective, other: &G2Projective) {
    if other.z.is_zero() {
        return;
    }
    if p.z.is_zero() {
        *p = *other;
        return;
    }
    let z1z1 = p.z.square();
    let z2z2 = other.z.square();
    let u1 = fq2_mul(p.x, z2z2);
    let u2 = fq2_mul(other.x, z1z1);
    let s1 = fq2_mul(p.y, fq2_mul(other.z, z2z2));
    let s2 = fq2_mul(other.y, fq2_mul(p.z, z1z1));
    if u1 == u2 && s1 == s2 {
        g2_double_in_place(p);
        return;
    }
    let h = u2 - u1;
    let i = h.double().square();
    let j = fq2_mul(h, i);
    let r = (s2 - s1).double();
    let v = fq2_mul(u1, i);
    let x3 = r.square() - j - v.double();
    let y3 = fq2_mul(r, v - x3) - fq2_mul(s1.double(), j);
    let z3 = fq2_mul((p.z + other.z).square() - z1z1 - z2z2, h);
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Fast batch normalization for BN254 `G2Projective` using `fq2_mul`.
#[inline]
pub(crate) fn g2_batch_normalize(points: &[G2Projective], out: &mut [G2Affine]) {
    let n = points.len();
    debug_assert_eq!(n, out.len());
    if n == 0 {
        return;
    }
    let mut prefix = Vec::with_capacity(n);
    let mut acc = Fq2::one();
    for p in points {
        prefix.push(acc);
        if !p.z.is_zero() {
            acc = fq2_mul(acc, p.z);
        }
    }
    let mut inv_acc = acc.inverse().expect("nonzero product of z coordinates");
    for i in (0..n).rev() {
        let p = points[i];
        if p.z.is_zero() {
            out[i] = G2Affine::new_unchecked(Fq2::zero(), Fq2::zero());
            out[i].infinity = true;
        } else {
            let z_inv = fq2_mul(prefix[i], inv_acc);
            inv_acc = fq2_mul(inv_acc, p.z);
            let z_inv_sq = z_inv.square();
            let x = fq2_mul(p.x, z_inv_sq);
            let y = fq2_mul(p.y, fq2_mul(z_inv_sq, z_inv));
            out[i] = G2Affine::new_unchecked(x, y);
        }
    }
}
