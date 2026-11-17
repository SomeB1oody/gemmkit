//! Emits the `gemmkit_x86_simd` cfg, which gates every x86 SIMD kernel and its dispatch arm
//!
//! A soft-float x86-64 target (for example `x86_64-unknown-none`) cannot enable SSE-family
//! target features: rustc rejects `#[target_feature(enable = "avx2")]` there
//! (`x86_softfloat_sse`, rust-lang/rust#117938). No stable cfg names the soft-float ABI, but
//! every hard-float x86-64 target has `sse2` in its baseline, so its absence identifies one.
//! Such a target takes the scalar kernel. 32-bit x86 is always hard-float (x87), so it keeps
//! the SIMD kernels with or without baseline `sse2`

use std::env;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(gemmkit_x86_simd)");

    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has_sse2 = features.split(',').any(|f| f == "sse2");

    if arch == "x86" || (arch == "x86_64" && has_sse2) {
        println!("cargo::rustc-cfg=gemmkit_x86_simd");
    }
}
