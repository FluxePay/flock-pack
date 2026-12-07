use std::any::{Any, TypeId};

pub(crate) mod glv;
pub(crate) mod gt;
pub(crate) mod msm;
pub(crate) mod pairing;

/// Safely casts a reference `&A` to `&B` when `A` and `B` are the same concrete type.
#[inline(always)]
pub(crate) fn cast_ref<A: 'static, B: 'static>(r: &A) -> Option<&B> {
    (r as &dyn Any).downcast_ref::<B>()
}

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
