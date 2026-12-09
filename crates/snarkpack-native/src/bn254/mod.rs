use ark_bn254::{Fq, Fq2, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ff::{Field, One, Zero};
use std::any::{Any, TypeId};

pub(crate) mod field;
pub(crate) mod glv;
pub(crate) mod gt;
pub(crate) mod msm;
pub(crate) mod pairing;

pub(crate) use field::{
    fq2_add, fq2_double, fq2_inverse, fq2_mul, fq2_mul_by_fp, fq2_neg, fq2_square, fq2_sub, fq_add,
    fq_double, fq_mul, fq_neg, fq_square, fq_sub,
};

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

/// Fast Jacobian doubling (`dbl-2009-l`, `a = 0`) for BN254 `G1Projective`.
#[inline(always)]
pub(crate) fn g1_double_in_place(p: &mut G1Projective) {
    if p.z.is_zero() {
        return;
    }
    let a = fq_square(p.x);
    let b = fq_square(p.y);
    let c = fq_square(b);
    let d = fq_double(fq_sub(fq_sub(fq_square(fq_add(p.x, b)), a), c));
    let e = fq_add(fq_double(a), a);
    let f = fq_square(e);
    let x3 = fq_sub(f, fq_double(d));
    let eight_c = fq_double(fq_double(fq_double(c)));
    let y3 = fq_sub(fq_mul(e, fq_sub(d, x3)), eight_c);
    let z3 = fq_double(fq_mul(p.y, p.z));
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Fast Jacobian mixed addition (`madd-2007-bl`) for BN254 `G1Projective += &G1Affine`.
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
    let z1z1 = fq_square(p.z);
    let u2 = fq_mul(other.x, z1z1);
    let s2 = fq_mul(fq_mul(other.y, p.z), z1z1);
    if p.x == u2 && p.y == s2 {
        g1_double_in_place(p);
        return;
    }
    let h = fq_sub(u2, p.x);
    let hh = fq_square(h);
    let i = fq_double(fq_double(hh));
    let j = fq_mul(h, i);
    let r = fq_double(fq_sub(s2, p.y));
    let v = fq_mul(p.x, i);
    let x3 = fq_sub(fq_sub(fq_square(r), j), fq_double(v));
    let y3 = fq_sub(fq_mul(r, fq_sub(v, x3)), fq_mul(fq_double(p.y), j));
    let z3 = fq_sub(fq_sub(fq_square(fq_add(p.z, h)), z1z1), hh);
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
    let z1z1 = fq_square(p.z);
    let z2z2 = fq_square(other.z);
    let u1 = fq_mul(p.x, z2z2);
    let u2 = fq_mul(other.x, z1z1);
    let s1 = fq_mul(fq_mul(p.y, other.z), z2z2);
    let s2 = fq_mul(fq_mul(other.y, p.z), z1z1);
    if u1 == u2 && s1 == s2 {
        g1_double_in_place(p);
        return;
    }
    let h = fq_sub(u2, u1);
    let i = fq_square(fq_double(h));
    let j = fq_mul(h, i);
    let r = fq_double(fq_sub(s2, s1));
    let v = fq_mul(u1, i);
    let x3 = fq_sub(fq_sub(fq_square(r), j), fq_double(v));
    let y3 = fq_sub(fq_mul(r, fq_sub(v, x3)), fq_mul(fq_double(s1), j));
    let z3 = fq_mul(fq_sub(fq_sub(fq_square(fq_add(p.z, other.z)), z1z1), z2z2), h);
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Fast Jacobian doubling (`dbl-2009-l`, `a = 0`) for BN254 `G2Projective`.
#[inline(always)]
pub(crate) fn g2_double_in_place(p: &mut G2Projective) {
    if p.z.is_zero() {
        return;
    }
    let a = fq2_square(p.x);
    let b = fq2_square(p.y);
    let c = fq2_square(b);
    let d = fq2_double(fq2_sub(fq2_sub(fq2_square(fq2_add(p.x, b)), a), c));
    let e = fq2_add(fq2_double(a), a);
    let f = fq2_square(e);
    let x3 = fq2_sub(f, fq2_double(d));
    let eight_c = fq2_double(fq2_double(fq2_double(c)));
    let y3 = fq2_sub(fq2_mul(e, fq2_sub(d, x3)), eight_c);
    let z3 = fq2_double(fq2_mul(p.y, p.z));
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Fast Jacobian mixed addition (`madd-2007-bl`) for BN254 `G2Projective += &G2Affine`.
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
    let z1z1 = fq2_square(p.z);
    let u2 = fq2_mul(other.x, z1z1);
    let s2 = fq2_mul(other.y, fq2_mul(p.z, z1z1));
    if p.x == u2 && p.y == s2 {
        g2_double_in_place(p);
        return;
    }
    let h = fq2_sub(u2, p.x);
    let hh = fq2_square(h);
    let i = fq2_double(fq2_double(hh));
    let j = fq2_mul(h, i);
    let r = fq2_double(fq2_sub(s2, p.y));
    let v = fq2_mul(p.x, i);
    let x3 = fq2_sub(fq2_sub(fq2_square(r), j), fq2_double(v));
    let y3 = fq2_sub(fq2_mul(r, fq2_sub(v, x3)), fq2_mul(fq2_double(p.y), j));
    let z3 = fq2_sub(fq2_sub(fq2_square(fq2_add(p.z, h)), z1z1), hh);
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Fast Jacobian addition (`add-2007-bl`) for BN254 `G2Projective += &G2Projective`.
#[inline(always)]
pub(crate) fn g2_add_in_place(p: &mut G2Projective, other: &G2Projective) {
    if other.z.is_zero() {
        return;
    }
    if p.z.is_zero() {
        *p = *other;
        return;
    }
    let z1z1 = fq2_square(p.z);
    let z2z2 = fq2_square(other.z);
    let u1 = fq2_mul(p.x, z2z2);
    let u2 = fq2_mul(other.x, z1z1);
    let s1 = fq2_mul(p.y, fq2_mul(other.z, z2z2));
    let s2 = fq2_mul(other.y, fq2_mul(p.z, z1z1));
    if u1 == u2 && s1 == s2 {
        g2_double_in_place(p);
        return;
    }
    let h = fq2_sub(u2, u1);
    let i = fq2_square(fq2_double(h));
    let j = fq2_mul(h, i);
    let r = fq2_double(fq2_sub(s2, s1));
    let v = fq2_mul(u1, i);
    let x3 = fq2_sub(fq2_sub(fq2_square(r), j), fq2_double(v));
    let y3 = fq2_sub(fq2_mul(r, fq2_sub(v, x3)), fq2_mul(fq2_double(s1), j));
    let z3 = fq2_mul(fq2_sub(fq2_sub(fq2_square(fq2_add(p.z, other.z)), z1z1), z2z2), h);
    p.x = x3;
    p.y = y3;
    p.z = z3;
}

/// Zero-allocation batch normalization for BN254 `G1Projective` using branchless `fq_mul`/`fq_square`.
#[inline]
pub(crate) fn g1_batch_normalize(
    points: &[G1Projective],
    out: &mut [G1Affine],
    prefix: &mut [Fq],
) {
    let n = points.len();
    debug_assert_eq!(n, out.len());
    debug_assert!(prefix.len() >= n);
    if n == 0 {
        return;
    }
    let mut acc = Fq::one();
    for (i, p) in points.iter().enumerate() {
        prefix[i] = acc;
        if !p.z.is_zero() {
            acc = fq_mul(acc, p.z);
        }
    }
    let mut inv_acc = acc.inverse().expect("nonzero product of z coordinates");
    for i in (0..n).rev() {
        let p = points[i];
        if p.z.is_zero() {
            out[i] = G1Affine::new_unchecked(Fq::zero(), Fq::zero());
            out[i].infinity = true;
        } else {
            let z_inv = fq_mul(prefix[i], inv_acc);
            inv_acc = fq_mul(inv_acc, p.z);
            let z_inv_sq = fq_square(z_inv);
            let x = fq_mul(p.x, z_inv_sq);
            let y = fq_mul(p.y, fq_mul(z_inv_sq, z_inv));
            out[i] = G1Affine::new_unchecked(x, y);
        }
    }
}

/// Montgomery batch inversion for guaranteed-nonzero `Fq` elements.
#[inline]
pub(crate) fn batch_invert_fq(vals: &mut [Fq], prefix: &mut [Fq]) {
    let n = vals.len();
    if n == 0 {
        return;
    }
    prefix[0] = vals[0];
    for i in 1..n {
        prefix[i] = fq_mul(prefix[i - 1], vals[i]);
    }
    let mut inv_acc = prefix[n - 1]
        .inverse()
        .expect("nonzero Fq batch inversion input");
    for i in (1..n).rev() {
        let v = vals[i];
        vals[i] = fq_mul(prefix[i - 1], inv_acc);
        inv_acc = fq_mul(inv_acc, v);
    }
    vals[0] = inv_acc;
}

/// Zero-allocation batch normalization for BN254 `G2Projective` using interleaved CIOS `fq2_mul`.
#[inline]
pub(crate) fn g2_batch_normalize(
    points: &[G2Projective],
    out: &mut [G2Affine],
    prefix: &mut [Fq2],
) {
    let n = points.len();
    debug_assert_eq!(n, out.len());
    debug_assert!(prefix.len() >= n);
    if n == 0 {
        return;
    }
    let mut acc = Fq2::one();
    for (i, p) in points.iter().enumerate() {
        prefix[i] = acc;
        if !p.z.is_zero() {
            acc = fq2_mul(acc, p.z);
        }
    }
    let mut inv_acc = fq2_inverse(acc).expect("nonzero product of z coordinates");
    for i in (0..n).rev() {
        let p = points[i];
        if p.z.is_zero() {
            out[i] = G2Affine::new_unchecked(Fq2::zero(), Fq2::zero());
            out[i].infinity = true;
        } else {
            let z_inv = fq2_mul(prefix[i], inv_acc);
            inv_acc = fq2_mul(inv_acc, p.z);
            let z_inv_sq = fq2_square(z_inv);
            let x = fq2_mul(p.x, z_inv_sq);
            let y = fq2_mul(p.y, fq2_mul(z_inv_sq, z_inv));
            out[i] = G2Affine::new_unchecked(x, y);
        }
    }
}
