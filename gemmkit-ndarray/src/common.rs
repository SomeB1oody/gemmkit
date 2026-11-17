//! Shared dims/strides extraction for the entry modules. The epilogue-gated entries need
//! bias/requant validation. That validation lives once in gemmkit's `adapter` module, a
//! raw-pointer-level surface shared with gemmkit's own checked entries. Each entry module
//! imports and reuses it instead of keeping a local copy
use super::*;

#[inline]
pub(crate) fn dims_strides<T, S: Data<Elem = T>>(
    a: &ArrayBase<S, Ix2>,
) -> (usize, usize, isize, isize) {
    let (r, c) = a.dim();
    let s = a.strides();
    (r, c, s[0], s[1])
}

/// Run `f` against the caller-owned workspace when one is given, and against this thread's
/// pooled workspace otherwise. Every `X` / `X_with` entry pair shares one body through this
pub(crate) fn with_ws<R>(ws: Option<&mut Workspace>, f: impl FnOnce(&mut Workspace) -> R) -> R {
    match ws {
        Some(ws) => f(ws),
        None => Workspace::with_thread_local(f),
    }
}
