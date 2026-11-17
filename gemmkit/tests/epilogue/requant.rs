//! Fused `i8` requantize epilogue tests: `gemm_i8_requant` (`i8` output) and `gemm_i8_requant_u8`
//! (`u8` output), both `RequantScale` variants (per-tensor, per-row). Each result is checked
//! bit-for-bit against an independent scalar model applied to a `gemm_i8`-computed exact `i32`
//! accumulator; since that accumulator is exact and ISA-independent, every oracle here holds
//! bitwise under any `GEMMKIT_REQUIRE_ISA` pin

use crate::common::Rng;
use gemmkit::{
    MatMut, MatRef, Parallelism, RequantScale, Requantize, gemm_i8, gemm_i8_requant,
    gemm_i8_requant_u8,
};

/// Independent scalar model for the `i8` requantize map: `clamp(zp + round_ne(scale*(acc +
/// bias)), -128, 127)`. Mirrors `KRequantize::apply`'s operation order (wrapping bias add, then
/// scale, then round, then zero-point, then clamp) but rounds with the std `round_ties_even`
/// rather than the kernel's `2^52` `round_ne_f64` trick, so a rounding regression in the kernel
/// is caught here instead of silently mirrored
fn ref_requant(acc: i32, bias: i32, scale: f32, zp: i32) -> i8 {
    let scaled = (f64::from(acc.wrapping_add(bias)) * f64::from(scale)).round_ties_even();
    let q = (scaled as i64).saturating_add(i64::from(zp));
    q.clamp(-128, 127) as i8
}

/// `n` pseudo-random `i8` values in `[-127, 127]`
fn make_i8(rng: &mut Rng, n: usize) -> Vec<i8> {
    (0..n)
        .map(|_| ((rng.next_u64() % 255) as i64 - 127) as i8)
        .collect()
}

/// Run `gemm_i8` for the exact `i32` accumulator, then `gemm_i8_requant` for the fused output,
/// and assert every element equals `ref_requant` applied to that accumulator: the `i32`
/// accumulation is exact and ISA-independent, so this holds bitwise under any ISA pin
fn check_requant(
    rng: &mut Rng,
    m: usize,
    k: usize,
    n: usize,
    scale: f32,
    zp: i32,
    has_bias: bool,
    row_major_c: bool,
    par: Parallelism,
    tag: &str,
) {
    let a = make_i8(rng, m * k); // col-major m x k
    let b = make_i8(rng, k * n); // col-major k x n
    let bias: Vec<i32> = if has_bias {
        (0..m)
            .map(|_| (rng.next_u64() % 2001) as i64 as i32 - 1000)
            .collect()
    } else {
        Vec::new()
    };
    let (rsc, csc) = if row_major_c {
        (n as isize, 1isize)
    } else {
        (1isize, m as isize)
    };

    // exact i32 accumulator via gemm_i8
    let mut acc = vec![0i32; m * n];
    {
        let ar = MatRef::new(&a, m, k, 1, m as isize);
        let br = MatRef::new(&b, k, n, 1, k as isize);
        let cm = MatMut::new(&mut acc, m, n, rsc, csc);
        gemm_i8(1, ar, br, 0, cm, par);
    }

    // fused requantize
    let mut c = vec![0i8; m * n];
    {
        let ar = MatRef::new(&a, m, k, 1, m as isize);
        let br = MatRef::new(&b, k, n, 1, k as isize);
        let cm = MatMut::new(&mut c, m, n, rsc, csc);
        let req = Requantize {
            scale: RequantScale::PerTensor(scale),
            zero_point: zp,
            bias: if has_bias { Some(&bias) } else { None },
        };
        gemm_i8_requant(ar, br, req, cm, par);
    }

    for j in 0..n {
        for i in 0..m {
            let idx = (i as isize * rsc + j as isize * csc) as usize;
            let bterm = if has_bias { bias[i] } else { 0 };
            let want = ref_requant(acc[idx], bterm, scale, zp);
            assert_eq!(
                c[idx], want,
                "{tag}: requant mismatch at ({i},{j}) acc={} [m={m} k={k} n={n}]",
                acc[idx],
            );
        }
    }
}

// shape, scale, zero-point, bias, C orientation, and parallelism swept against ref_requant
#[test]
fn requant_bitwise_matrix() {
    let mut rng = Rng::new(0x9111);
    for &(m, k, n) in &[(17usize, 20usize, 19usize), (32, 40, 24), (48, 300, 33)] {
        for &scale in &[0.003f32, 0.5, 1.0, 7.25] {
            for &zp in &[-128i32, -13, 0, 27, 127] {
                for has_bias in [false, true] {
                    for row_major in [false, true] {
                        for par in [Parallelism::Serial, Parallelism::Rayon(8)] {
                            check_requant(
                                &mut rng, m, k, n, scale, zp, has_bias, row_major, par, "matrix",
                            );
                        }
                    }
                }
            }
        }
    }
}

/// `gemm_i8_requant` and `gemm_i8_requant_unchecked` both call into `execute_int_requant`
/// independently (neither delegates to the other), so compare them directly, bit-for-bit, on a
/// driver-shaped case (m, n, k > 16, with bias)
#[test]
fn requant_unchecked_matches_checked() {
    use gemmkit::gemm_i8_requant_unchecked;

    let mut rng = Rng::new(0x5EED_1234);
    let (m, k, n) = (32usize, 40usize, 24usize);
    let a = make_i8(&mut rng, m * k);
    let b = make_i8(&mut rng, k * n);
    let bias: Vec<i32> = (0..m)
        .map(|_| (rng.next_u64() % 2001) as i64 as i32 - 1000)
        .collect();
    let (scale, zp) = (0.5f32, 13i32);
    let (rsc, csc) = (1isize, m as isize);
    let par = Parallelism::Serial;

    let mut c_checked = vec![0i8; m * n];
    {
        let ar = MatRef::new(&a, m, k, 1, m as isize);
        let br = MatRef::new(&b, k, n, 1, k as isize);
        let cm = MatMut::new(&mut c_checked, m, n, rsc, csc);
        let req = Requantize {
            scale: RequantScale::PerTensor(scale),
            zero_point: zp,
            bias: Some(&bias),
        };
        gemm_i8_requant(ar, br, req, cm, par);
    }

    let mut c_unchecked = vec![0i8; m * n];
    // SAFETY: valid in-bounds col-major layouts; C aliases neither A/B nor the (per-row,
    // length-m) bias
    unsafe {
        gemm_i8_requant_unchecked(
            &mut gemmkit::Workspace::new(),
            m,
            k,
            n,
            a.as_ptr(),
            1,
            m as isize,
            b.as_ptr(),
            1,
            k as isize,
            scale,
            core::ptr::null(),
            false,
            zp,
            bias.as_ptr(),
            true,
            c_unchecked.as_mut_ptr(),
            rsc,
            csc,
            par,
        );
    }

    assert_eq!(
        c_checked, c_unchecked,
        "requant unchecked != checked [m={m} k={k} n={n}]"
    );
}

/// The raw `gemm_i8_requant_unchecked` over a reused caller-owned `Workspace` must match the
/// checked `gemm_i8_requant_with` twin bit-for-bit on a driver-shaped case (with bias)
#[test]
fn requant_unchecked_with_matches_checked() {
    use gemmkit::{Workspace, gemm_i8_requant_unchecked, gemm_i8_requant_with};

    let mut rng = Rng::new(0x5EED_5678);
    let (m, k, n) = (24usize, 33usize, 40usize);
    let a = make_i8(&mut rng, m * k);
    let b = make_i8(&mut rng, k * n);
    let bias: Vec<i32> = (0..m)
        .map(|_| (rng.next_u64() % 2001) as i64 as i32 - 1000)
        .collect();
    let (scale, zp) = (0.5f32, 13i32);
    let (rsc, csc) = (1isize, m as isize);
    let par = Parallelism::Serial;

    let mut c_checked = vec![0i8; m * n];
    {
        let mut ws = Workspace::new();
        let ar = MatRef::new(&a, m, k, 1, m as isize);
        let br = MatRef::new(&b, k, n, 1, k as isize);
        let cm = MatMut::new(&mut c_checked, m, n, rsc, csc);
        let req = Requantize {
            scale: RequantScale::PerTensor(scale),
            zero_point: zp,
            bias: Some(&bias),
        };
        gemm_i8_requant_with(&mut ws, ar, br, req, cm, par);
    }

    let mut c_unchecked = vec![0i8; m * n];
    let mut ws = Workspace::new();
    // SAFETY: valid in-bounds col-major layouts; C aliases neither A/B nor the (per-row, length-m)
    // bias
    unsafe {
        gemm_i8_requant_unchecked(
            &mut ws,
            m,
            k,
            n,
            a.as_ptr(),
            1,
            m as isize,
            b.as_ptr(),
            1,
            k as isize,
            scale,
            core::ptr::null(),
            false,
            zp,
            bias.as_ptr(),
            true,
            c_unchecked.as_mut_ptr(),
            rsc,
            csc,
            par,
        );
    }

    assert_eq!(
        c_checked, c_unchecked,
        "requant unchecked_with != checked [m={m} k={k} n={n}]"
    );
}

/// Hardcoded round-half-to-even ties, independent of `ref_requant`: each row is a `1x1` product
/// giving an exact `acc`, and `scale = 0.5` lands `scale*acc` on a half-integer. A
/// round-half-up/away regression would flip a result such as 0.5->1 or 2.5->3
#[test]
fn requant_ties_even_exact() {
    let a: [i8; 6] = [1, 3, 5, 7, -1, -3];
    let b: [i8; 1] = [1];
    // scale=0.5: 0.5->0, 1.5->2, 2.5->2, 3.5->4, -0.5->0, -1.5->-2 (ties to even)
    let expect: [i8; 6] = [0, 2, 2, 4, 0, -2];
    let mut c = [0i8; 6];
    gemm_i8_requant(
        MatRef::from_col_major(&a, 6, 1),
        MatRef::from_col_major(&b, 1, 1),
        Requantize {
            scale: RequantScale::PerTensor(0.5),
            zero_point: 0,
            bias: None,
        },
        MatMut::from_col_major(&mut c, 6, 1),
        Parallelism::Serial,
    );
    assert_eq!(c, expect, "round-half-to-even ties");
}

/// Round-half-to-even ties (incl. odd zero-point) and saturation both ends
#[test]
fn requant_ties_and_saturation() {
    let mut rng = Rng::new(0x7135);
    // A large scale drives many outputs to the +/-clamp; a range of k exercises exact-tie
    // half-integers as scale*acc lands on x.5
    for &k in &[1usize, 8, 300, 1000, 5000] {
        check_requant(
            &mut rng,
            20,
            k,
            18,
            0.5,
            3,
            true,
            false,
            Parallelism::Serial,
            "ties",
        );
        check_requant(
            &mut rng,
            20,
            k,
            18,
            100.0,
            120,
            false,
            false,
            Parallelism::Serial,
            "sat+",
        );
        check_requant(
            &mut rng,
            20,
            k,
            18,
            100.0,
            -120,
            true,
            true,
            Parallelism::Rayon(8),
            "sat-",
        );
    }
}

/// `m*n*k = 24^3`, well under `i8_vnni_min_par_mnk`'s default gate, driven under `Rayon(8)`: on
/// a build that auto-selects VNNI, this hands the problem to the widen `IntGemmQ` fallback
/// instead. The 2 kernels are bit-identical, so `check_requant`'s oracle still holds either way
#[test]
fn requant_small_parallel_fallback() {
    let mut rng = Rng::new(0xFA11);
    check_requant(
        &mut rng,
        24,
        24,
        24,
        0.01,
        5,
        true,
        false,
        Parallelism::Rayon(8),
        "small-par",
    );
}

/// Run `gemm_i8_requant` (col-major `m x k` A, `k x n` B, per-tensor scale) into a C with the
/// given strides and return the (possibly padded) `i8` buffer of length `buflen`
fn run_requant(
    a: &[i8],
    b: &[i8],
    m: usize,
    k: usize,
    n: usize,
    scale: f32,
    zp: i32,
    bias: Option<&[i32]>,
    rsc: isize,
    csc: isize,
    buflen: usize,
    par: Parallelism,
) -> Vec<i8> {
    let mut c = vec![0i8; buflen];
    let ar = MatRef::new(a, m, k, 1, m as isize);
    let br = MatRef::new(b, k, n, 1, k as isize);
    let cm = MatMut::new(&mut c, m, n, rsc, csc);
    let req = Requantize {
        scale: RequantScale::PerTensor(scale),
        zero_point: zp,
        bias,
    };
    gemm_i8_requant(ar, br, req, cm, par);
    c
}

/// The vectorized requant store (unit-stride C, taken for a full lane-run) must agree
/// **bit-for-bit** with the scalar `apply` map (a strided C forces the scalar path for every
/// element, per `apply_store`'s `rsc == 1` gate). `m = 64` spans several full lane-runs on every
/// vector ISA; a `PerRow` bias including `i32::MAX`/`i32::MIN` exercises the wrapping integer
/// bias-add on both paths. No independent oracle needed: the 2 layouts are each other's reference
#[test]
fn requant_vector_scalar_bitwise() {
    let mut rng = Rng::new(0xB17E_5CA1);
    let (m, k, n) = (64usize, 37usize, 9usize);
    let a = make_i8(&mut rng, m * k);
    let b = make_i8(&mut rng, k * n);
    // Per-row bias including the wrapping bias-add extremes
    let bias: Vec<i32> = (0..m)
        .map(|i| match i % 5 {
            0 => i32::MAX,
            1 => i32::MIN,
            2 => 1000,
            3 => -1000,
            _ => (rng.next_u64() % 4001) as i64 as i32 - 2000,
        })
        .collect();

    for has_bias in [false, true] {
        let bias_opt = if has_bias {
            Some(bias.as_slice())
        } else {
            None
        };
        for &scale in &[1.0f32, 0.0078125, 0.1, 1e30, 1e-30] {
            for &zp in &[0i32, -128, 127] {
                // (1) unit-stride col-major C: full lane-runs take the vector store path
                let unit = run_requant(
                    &a,
                    &b,
                    m,
                    k,
                    n,
                    scale,
                    zp,
                    bias_opt,
                    1,
                    m as isize,
                    m * n,
                    Parallelism::Serial,
                );
                // (2) strided C (rsc = 2): forces the scalar map for every element
                let strided = run_requant(
                    &a,
                    &b,
                    m,
                    k,
                    n,
                    scale,
                    zp,
                    bias_opt,
                    2,
                    (2 * m) as isize,
                    2 * m * n,
                    Parallelism::Serial,
                );
                for j in 0..n {
                    for i in 0..m {
                        assert_eq!(
                            unit[i + j * m],
                            strided[2 * i + j * (2 * m)],
                            "vector != scalar has_bias={has_bias} scale={scale} zp={zp} at ({i},{j})",
                        );
                    }
                }
            }
        }
    }
}

/// Round-half-to-even ties through the vector store path. `m = 37` exceeds every ISA's `i32`
/// lane width (16 lanes, the AVX-512F max), so a unit-stride C hits at least 1 full lane-run
/// under the vector store, plus a sub-lane tail; `1x1` products with `scale = 0.5` land
/// `scale*acc` on exact half-integers for odd `acc`. Checked against `ref_requant` (std
/// `round_ties_even`, independent of the kernel), so a round-half-up/away regression in the
/// vector path flips the tie
#[test]
fn requant_vector_ties() {
    let m = 37usize;
    let (k, n) = (1usize, 1usize);
    // acc[i] = a[i]*1, spread across both parities so odd acc gives x.5 ties
    let a: Vec<i8> = (0..m).map(|i| (i as i32 - 18) as i8).collect();
    let b: [i8; 1] = [1];
    let scale = 0.5f32;
    let zp = 3i32; // odd zero-point joins in integer after the round
    let mut c = vec![0i8; m * n];
    {
        let ar = MatRef::new(&a, m, k, 1, m as isize);
        let br = MatRef::new(&b, k, n, 1, k as isize);
        let cm = MatMut::new(&mut c, m, n, 1, m as isize);
        gemm_i8_requant(
            ar,
            br,
            Requantize {
                scale: RequantScale::PerTensor(scale),
                zero_point: zp,
                bias: None,
            },
            cm,
            Parallelism::Serial,
        );
    }
    for i in 0..m {
        let want = ref_requant(a[i] as i32, 0, scale, zp);
        assert_eq!(c[i], want, "ties vector path at row {i} acc={}", a[i]);
    }
}

/// Accumulator and bias driven into the `i32` wrapping / f64-magnitude corners of the map
/// (`a`/`b` in `{-128, 127}`, a per-row bias at the `i32` extremes): the vector (unit-stride) and
/// scalar (strided) paths must requantize identically. `scale = 1e30` pushes the scaled value
/// past `round_ne_f64`'s `2^52` pass-through threshold and on into the post-round saturating
/// clamp at the output band's `LO`/`HI`
#[test]
fn requant_vector_extreme_acc() {
    let (m, k, n) = (37usize, 1usize, 7usize);
    let a: Vec<i8> = (0..m * k)
        .map(|i| if i % 2 == 0 { -128 } else { 127 })
        .collect();
    let b: Vec<i8> = (0..k * n)
        .map(|j| if j % 2 == 0 { 127 } else { -128 })
        .collect();
    let bias: Vec<i32> = (0..m)
        .map(|i| match i % 4 {
            0 => i32::MAX,
            1 => i32::MIN,
            2 => i32::MAX - 200,
            _ => i32::MIN + 200,
        })
        .collect();
    for &scale in &[1.0f32, 1e-9, 0.5, 1e30] {
        for &zp in &[0i32, -128, 127] {
            let unit = run_requant(
                &a,
                &b,
                m,
                k,
                n,
                scale,
                zp,
                Some(&bias),
                1,
                m as isize,
                m * n,
                Parallelism::Serial,
            );
            let strided = run_requant(
                &a,
                &b,
                m,
                k,
                n,
                scale,
                zp,
                Some(&bias),
                2,
                (2 * m) as isize,
                2 * m * n,
                Parallelism::Serial,
            );
            for j in 0..n {
                for i in 0..m {
                    assert_eq!(
                        unit[i + j * m],
                        strided[2 * i + j * (2 * m)],
                        "extreme vector != scalar scale={scale} zp={zp} at ({i},{j})",
                    );
                }
            }
        }
    }
}

/// Degenerate `k == 0`: C fills with `clamp(zp + round_ne(scale*bias), -128, 127)`, which is
/// `zp` alone wherever bias is absent or 0
#[test]
fn requant_degenerate_k0() {
    let m = 12usize;
    let n = 10usize;
    let bias: Vec<i32> = (0..m).map(|i| i as i32 * 40 - 200).collect();
    let a: Vec<i8> = Vec::new();
    let b: Vec<i8> = Vec::new();
    let scale = 0.5f32;
    let zp = 7i32;
    let mut c = vec![99i8; m * n];
    {
        let ar = MatRef::new(&a, m, 0, 1, m as isize);
        let br = MatRef::new(&b, 0, n, 1, 0);
        let cm = MatMut::new(&mut c, m, n, 1, m as isize);
        let req = Requantize {
            scale: RequantScale::PerTensor(scale),
            zero_point: zp,
            bias: Some(&bias),
        };
        gemm_i8_requant(ar, br, req, cm, Parallelism::Serial);
    }
    for j in 0..n {
        for i in 0..m {
            let want = ref_requant(0, bias[i], scale, zp);
            assert_eq!(c[i + j * m], want, "degenerate requant ({i},{j})");
        }
    }
}

// a zero requantize scale must panic
#[test]
#[should_panic(expected = "scale")]
fn requant_bad_scale() {
    let a = vec![0i8; 16];
    let b = vec![0i8; 16];
    let mut c = vec![0i8; 16];
    let req = Requantize {
        scale: RequantScale::PerTensor(0.0),
        zero_point: 0,
        bias: None,
    };
    gemm_i8_requant(
        MatRef::from_col_major(&a, 4, 4),
        MatRef::from_col_major(&b, 4, 4),
        req,
        MatMut::from_col_major(&mut c, 4, 4),
        Parallelism::Serial,
    );
}

// a zero_point outside the i8 output band [-128, 127] must panic
#[test]
#[should_panic(expected = "zero_point")]
fn requant_bad_zp() {
    let a = vec![0i8; 16];
    let b = vec![0i8; 16];
    let mut c = vec![0i8; 16];
    let req = Requantize {
        scale: RequantScale::PerTensor(1.0),
        zero_point: 200,
        bias: None,
    };
    gemm_i8_requant(
        MatRef::from_col_major(&a, 4, 4),
        MatRef::from_col_major(&b, 4, 4),
        req,
        MatMut::from_col_major(&mut c, 4, 4),
        Parallelism::Serial,
    );
}

// a bias slice whose length does not match A.rows must panic
#[test]
#[should_panic(expected = "bias length")]
fn requant_bad_bias_len() {
    let a = vec![0i8; 16];
    let b = vec![0i8; 16];
    let mut c = vec![0i8; 16];
    let bias = vec![0i32; 3];
    let req = Requantize {
        scale: RequantScale::PerTensor(1.0),
        zero_point: 0,
        bias: Some(&bias),
    };
    gemm_i8_requant(
        MatRef::from_col_major(&a, 4, 4),
        MatRef::from_col_major(&b, 4, 4),
        req,
        MatMut::from_col_major(&mut c, 4, 4),
        Parallelism::Serial,
    );
}

// u8-output requantize (the ONNX QLinearMatMul activation convention, clamp band [0, 255])
// Same bit-exactness bar as the i8 path: the i32 accumulation is exact and ISA-independent, so
// every oracle below holds bitwise under any GEMMKIT_REQUIRE_ISA pin. Every expected value below
// comes from an independent model or a hardcoded constant, never a machine-computed number

/// Independent scalar model for the `u8` requantize map: `clamp(zp + round_ne(scale*(acc +
/// bias)), 0, 255)`. `acc` is an exact `i64` sum supplied by the caller (computed directly or
/// hardcoded), and rounding uses the std `round_ties_even`, not the kernel's `2^52`
/// `round_ne_f64` trick
fn ref_requant_u8(acc: i64, bias: i32, scale: f32, zp: i32) -> u8 {
    let scaled = ((acc + i64::from(bias)) as f64 * f64::from(scale)).round_ties_even();
    let q = (scaled as i64).saturating_add(i64::from(zp));
    q.clamp(0, 255) as u8
}

/// Run `gemm_i8_requant_u8` (col-major `m x k` A, `k x n` B, per-tensor scale) into a `u8` C
/// with the given strides, returning the (possibly padded) buffer of length `buflen`
fn run_requant_u8(
    a: &[i8],
    b: &[i8],
    m: usize,
    k: usize,
    n: usize,
    scale: f32,
    zp: i32,
    bias: Option<&[i32]>,
    rsc: isize,
    csc: isize,
    buflen: usize,
    par: Parallelism,
) -> Vec<u8> {
    let mut c = vec![0u8; buflen];
    let ar = MatRef::new(a, m, k, 1, m as isize);
    let br = MatRef::new(b, k, n, 1, k as isize);
    let cm = MatMut::new(&mut c, m, n, rsc, csc);
    let req = Requantize {
        scale: RequantScale::PerTensor(scale),
        zero_point: zp,
        bias,
    };
    gemm_i8_requant_u8(ar, br, req, cm, par);
    c
}

/// General shape (mixed signs), bias `Some`/`None`, scale + zero-point sweep including `zp = 0`
/// and `zp = 255`, compared against `ref_requant_u8` fed the independently computed `i64`
/// accumulator. `|acc| <= k*127^2 ~= 661k` here, far inside `i32`, so the kernel's `i32`
/// accumulation carries exactly the same value as the model's `i64` sum
#[test]
fn requant_u8_matches_reference() {
    let mut rng = Rng::new(0x0075_8000);
    let (m, k, n) = (37usize, 41usize, 19usize);
    let a = make_i8(&mut rng, m * k); // col-major m x k
    let b = make_i8(&mut rng, k * n); // col-major k x n

    // Exact i64 accumulator: the plain C[i,j] = sum_p A[i,p]*B[p,j] matmul over the col-major
    // layouts, computed directly rather than through any gemmkit entry point
    let mut acc = vec![0i64; m * n];
    for j in 0..n {
        for i in 0..m {
            let mut s = 0i64;
            for p in 0..k {
                s += i64::from(a[i + p * m]) * i64::from(b[p + j * k]);
            }
            acc[i + j * m] = s;
        }
    }

    let bias: Vec<i32> = (0..m)
        .map(|_| (rng.next_u64() % 2001) as i64 as i32 - 1000)
        .collect();

    for has_bias in [false, true] {
        let bias_opt = if has_bias {
            Some(bias.as_slice())
        } else {
            None
        };
        for &scale in &[0.003f32, 0.05, 0.5, 1.0, 7.25] {
            for &zp in &[0i32, 1, 128, 200, 255] {
                let c = run_requant_u8(
                    &a,
                    &b,
                    m,
                    k,
                    n,
                    scale,
                    zp,
                    bias_opt,
                    1,
                    m as isize,
                    m * n,
                    Parallelism::Serial,
                );
                for j in 0..n {
                    for i in 0..m {
                        let bterm = if has_bias { bias[i] } else { 0 };
                        let want = ref_requant_u8(acc[i + j * m], bterm, scale, zp);
                        assert_eq!(
                            c[i + j * m],
                            want,
                            "u8 requant mismatch at ({i},{j}) acc={} has_bias={has_bias} scale={scale} zp={zp}",
                            acc[i + j * m],
                        );
                    }
                }
            }
        }
    }
}

/// `gemm_i8_requant_u8` and `gemm_i8_requant_u8_unchecked` both call into `execute_int_requant`
/// independently (neither delegates to the other), so compare them directly, bit-for-bit, on a
/// driver-shaped case (m, n, k > 16, with bias)
#[test]
fn requant_u8_unchecked_matches_checked() {
    use gemmkit::gemm_i8_requant_u8_unchecked;

    let mut rng = Rng::new(0x0075_5EED);
    let (m, k, n) = (32usize, 40usize, 24usize);
    let a = make_i8(&mut rng, m * k);
    let b = make_i8(&mut rng, k * n);
    let bias: Vec<i32> = (0..m)
        .map(|_| (rng.next_u64() % 2001) as i64 as i32 - 1000)
        .collect();
    let (scale, zp) = (0.5f32, 13i32);
    let (rsc, csc) = (1isize, m as isize);
    let par = Parallelism::Serial;

    let mut c_checked = vec![0u8; m * n];
    {
        let ar = MatRef::new(&a, m, k, 1, m as isize);
        let br = MatRef::new(&b, k, n, 1, k as isize);
        let cm = MatMut::new(&mut c_checked, m, n, rsc, csc);
        let req = Requantize {
            scale: RequantScale::PerTensor(scale),
            zero_point: zp,
            bias: Some(&bias),
        };
        gemm_i8_requant_u8(ar, br, req, cm, par);
    }

    let mut c_unchecked = vec![0u8; m * n];
    // SAFETY: valid in-bounds col-major layouts; C aliases neither A/B nor the (per-row,
    // length-m) bias
    unsafe {
        gemm_i8_requant_u8_unchecked(
            &mut gemmkit::Workspace::new(),
            m,
            k,
            n,
            a.as_ptr(),
            1,
            m as isize,
            b.as_ptr(),
            1,
            k as isize,
            scale,
            core::ptr::null(),
            false,
            zp,
            bias.as_ptr(),
            true,
            c_unchecked.as_mut_ptr(),
            rsc,
            csc,
            par,
        );
    }

    assert_eq!(
        c_checked, c_unchecked,
        "u8 requant unchecked != checked [m={m} k={k} n={n}]"
    );
}

/// The raw `gemm_i8_requant_u8_unchecked` over a reused caller-owned `Workspace` must match the
/// checked `gemm_i8_requant_u8_with` twin bit-for-bit on a driver-shaped case (with bias)
#[test]
fn requant_u8_unchecked_with_matches_checked() {
    use gemmkit::{Workspace, gemm_i8_requant_u8_unchecked, gemm_i8_requant_u8_with};

    let mut rng = Rng::new(0x0075_5E5E);
    let (m, k, n) = (24usize, 33usize, 40usize);
    let a = make_i8(&mut rng, m * k);
    let b = make_i8(&mut rng, k * n);
    let bias: Vec<i32> = (0..m)
        .map(|_| (rng.next_u64() % 2001) as i64 as i32 - 1000)
        .collect();
    let (scale, zp) = (0.5f32, 200i32);
    let (rsc, csc) = (1isize, m as isize);
    let par = Parallelism::Serial;

    let mut c_checked = vec![0u8; m * n];
    {
        let mut ws = Workspace::new();
        let ar = MatRef::new(&a, m, k, 1, m as isize);
        let br = MatRef::new(&b, k, n, 1, k as isize);
        let cm = MatMut::new(&mut c_checked, m, n, rsc, csc);
        let req = Requantize {
            scale: RequantScale::PerTensor(scale),
            zero_point: zp,
            bias: Some(&bias),
        };
        gemm_i8_requant_u8_with(&mut ws, ar, br, req, cm, par);
    }

    let mut c_unchecked = vec![0u8; m * n];
    let mut ws = Workspace::new();
    // SAFETY: valid in-bounds col-major layouts; C aliases neither A/B nor the (per-row, length-m)
    // bias
    unsafe {
        gemm_i8_requant_u8_unchecked(
            &mut ws,
            m,
            k,
            n,
            a.as_ptr(),
            1,
            m as isize,
            b.as_ptr(),
            1,
            k as isize,
            scale,
            core::ptr::null(),
            false,
            zp,
            bias.as_ptr(),
            true,
            c_unchecked.as_mut_ptr(),
            rsc,
            csc,
            par,
        );
    }

    assert_eq!(
        c_checked, c_unchecked,
        "u8 requant unchecked_with != checked [m={m} k={k} n={n}]"
    );
}

/// Crafted `1x1` accumulators with `scale = 1000.0` drive both clamp rails: every positive
/// product saturates to `255`, every negative product to `0`. Hardcoded expected bytes, with
/// both rails asserted present so a regression collapsing one rail into the other is caught
#[test]
fn requant_u8_saturates() {
    let a: [i8; 8] = [127, -128, 100, -100, 1, -1, 64, -64];
    let b: [i8; 1] = [1];
    let mut c = [0u8; 8];
    gemm_i8_requant_u8(
        MatRef::from_col_major(&a, 8, 1),
        MatRef::from_col_major(&b, 1, 1),
        Requantize {
            scale: RequantScale::PerTensor(1000.0),
            zero_point: 0,
            bias: None,
        },
        MatMut::from_col_major(&mut c, 8, 1),
        Parallelism::Serial,
    );
    let expect: [u8; 8] = [255, 0, 255, 0, 255, 0, 255, 0];
    assert_eq!(c, expect, "u8 saturation rails");
    assert!(
        c.contains(&0) && c.contains(&255),
        "both u8 rails must be present"
    );
}

/// Hardcoded round-half-to-even ties in the `u8` domain, independent of `ref_requant_u8`: each
/// row is a `1x1` product with `scale = 0.5`, landing `scale*acc` on a half-integer, then a
/// nonzero `zp = 10` joins in integer after the round. Ties land both above the zero-point
/// (12, 14) and below it (8, 6); a round-half-up/away regression would instead give 13, 15, 7, 5
#[test]
fn requant_u8_ties_even_exact() {
    let a: [i8; 6] = [1, 5, 9, -1, -5, -9];
    let b: [i8; 1] = [1];
    // scale=0.5, zp=10: 0.5->0, 2.5->2, 4.5->4, -0.5->0, -2.5->-2, -4.5->-4, then + zp
    let expect: [u8; 6] = [10, 12, 14, 10, 8, 6];
    let mut c = [0u8; 6];
    gemm_i8_requant_u8(
        MatRef::from_col_major(&a, 6, 1),
        MatRef::from_col_major(&b, 1, 1),
        Requantize {
            scale: RequantScale::PerTensor(0.5),
            zero_point: 10,
            bias: None,
        },
        MatMut::from_col_major(&mut c, 6, 1),
        Parallelism::Serial,
    );
    assert_eq!(c, expect, "u8 round-half-to-even ties");
}

/// The `u8` twin of `requant_vector_scalar_bitwise`: the vectorized requant store (unit-stride
/// C) must agree **bit-for-bit** with the scalar `apply` map (a strided C forces the scalar
/// path). `m = 64` spans several full lane-runs on every vector ISA; a `PerRow` bias including
/// `i32::MAX`/`i32::MIN` exercises the wrapping integer bias-add on both paths. `requant_store`
/// writes only the low byte of each clamped lane, so this is the end-to-end check that the byte
/// it writes for a `[0, 255]`-clamped value matches the scalar `u8` cast, not just the `i8` one
#[test]
fn requant_u8_vector_scalar_bitwise() {
    let mut rng = Rng::new(0x0075_B17E);
    let (m, k, n) = (64usize, 37usize, 9usize);
    let a = make_i8(&mut rng, m * k);
    let b = make_i8(&mut rng, k * n);
    // Per-row bias including the wrapping bias-add extremes
    let bias: Vec<i32> = (0..m)
        .map(|i| match i % 5 {
            0 => i32::MAX,
            1 => i32::MIN,
            2 => 1000,
            3 => -1000,
            _ => (rng.next_u64() % 4001) as i64 as i32 - 2000,
        })
        .collect();

    for has_bias in [false, true] {
        let bias_opt = if has_bias {
            Some(bias.as_slice())
        } else {
            None
        };
        for &scale in &[1.0f32, 0.0078125, 0.1, 1e30, 1e-30] {
            for &zp in &[0i32, 128, 255] {
                // (1) unit-stride col-major C: full lane-runs take the vector store path
                let unit = run_requant_u8(
                    &a,
                    &b,
                    m,
                    k,
                    n,
                    scale,
                    zp,
                    bias_opt,
                    1,
                    m as isize,
                    m * n,
                    Parallelism::Serial,
                );
                // (2) strided C (rsc = 2): forces the scalar map for every element
                let strided = run_requant_u8(
                    &a,
                    &b,
                    m,
                    k,
                    n,
                    scale,
                    zp,
                    bias_opt,
                    2,
                    (2 * m) as isize,
                    2 * m * n,
                    Parallelism::Serial,
                );
                for j in 0..n {
                    for i in 0..m {
                        assert_eq!(
                            unit[i + j * m],
                            strided[2 * i + j * (2 * m)],
                            "u8 vector != scalar has_bias={has_bias} scale={scale} zp={zp} at ({i},{j})",
                        );
                    }
                }
            }
        }
    }
}

/// Degenerate `k == 0` (`u8` output): C fills with `clamp(zp + round_ne(scale*bias), 0, 255)`,
/// checked with and without a per-row bias against `ref_requant_u8`
#[test]
fn requant_u8_zero_k_degenerate() {
    let m = 12usize;
    let n = 10usize;
    let bias: Vec<i32> = (0..m).map(|i| i as i32 * 60 - 300).collect();
    let a: Vec<i8> = Vec::new();
    let b: Vec<i8> = Vec::new();
    let scale = 0.5f32;
    let zp = 20i32;
    for has_bias in [false, true] {
        let bias_opt = if has_bias {
            Some(bias.as_slice())
        } else {
            None
        };
        let mut c = vec![7u8; m * n];
        {
            let ar = MatRef::new(&a, m, 0, 1, m as isize);
            let br = MatRef::new(&b, 0, n, 1, 0);
            let cm = MatMut::new(&mut c, m, n, 1, m as isize);
            let req = Requantize {
                scale: RequantScale::PerTensor(scale),
                zero_point: zp,
                bias: bias_opt,
            };
            gemm_i8_requant_u8(ar, br, req, cm, Parallelism::Serial);
        }
        for j in 0..n {
            for i in 0..m {
                let bterm = if has_bias { bias[i] } else { 0 };
                let want = ref_requant_u8(0, bterm, scale, zp);
                assert_eq!(
                    c[i + j * m],
                    want,
                    "u8 degenerate ({i},{j}) has_bias={has_bias}"
                );
            }
        }
    }
}

// a zero_point above 255 (u8 output) must panic
#[test]
#[should_panic(expected = "zero_point")]
fn requant_u8_bad_zp_high() {
    let a = vec![0i8; 16];
    let b = vec![0i8; 16];
    let mut c = vec![0u8; 16];
    let req = Requantize {
        scale: RequantScale::PerTensor(1.0),
        zero_point: 256,
        bias: None,
    };
    gemm_i8_requant_u8(
        MatRef::from_col_major(&a, 4, 4),
        MatRef::from_col_major(&b, 4, 4),
        req,
        MatMut::from_col_major(&mut c, 4, 4),
        Parallelism::Serial,
    );
}

// a negative zero_point (u8 output) must panic
#[test]
#[should_panic(expected = "zero_point")]
fn requant_u8_bad_zp_low() {
    let a = vec![0i8; 16];
    let b = vec![0i8; 16];
    let mut c = vec![0u8; 16];
    let req = Requantize {
        scale: RequantScale::PerTensor(1.0),
        zero_point: -1,
        bias: None,
    };
    gemm_i8_requant_u8(
        MatRef::from_col_major(&a, 4, 4),
        MatRef::from_col_major(&b, 4, 4),
        req,
        MatMut::from_col_major(&mut c, 4, 4),
        Parallelism::Serial,
    );
}

// a bias slice whose length does not match A.rows must panic (u8 output)
#[test]
#[should_panic(expected = "bias length")]
fn requant_u8_bad_bias_len() {
    let a = vec![0i8; 16];
    let b = vec![0i8; 16];
    let mut c = vec![0u8; 16];
    let bias = vec![0i32; 3];
    let req = Requantize {
        scale: RequantScale::PerTensor(1.0),
        zero_point: 0,
        bias: Some(&bias),
    };
    gemm_i8_requant_u8(
        MatRef::from_col_major(&a, 4, 4),
        MatRef::from_col_major(&b, 4, 4),
        req,
        MatMut::from_col_major(&mut c, 4, 4),
        Parallelism::Serial,
    );
}

// Per-channel requantize scales (RequantScale::PerRow). Same bit-exactness bar as the
// per-tensor path above (the i32 accumulation is exact and ISA-independent), so every oracle
// below holds bitwise under any GEMMKIT_REQUIRE_ISA pin, on both output types and both C
// orientations. The scale is resolved at (r, c) by the same match arm that resolves the bias
// (KRequantize::apply), so a PerTensor(s) and a PerRow(&[s; m]) feed identical f64 arithmetic at
// a shared scale value and are bitwise-equal

/// Run `gemm_i8_requant` (col-major `m x k` A, `k x n` B) with an explicit [`RequantScale`] into
/// a C with the given strides, returning the (possibly padded) `i8` buffer of length `buflen`
fn run_requant_scale(
    a: &[i8],
    b: &[i8],
    m: usize,
    k: usize,
    n: usize,
    scale: RequantScale<'_>,
    zp: i32,
    bias: Option<&[i32]>,
    rsc: isize,
    csc: isize,
    buflen: usize,
    par: Parallelism,
) -> Vec<i8> {
    let mut c = vec![0i8; buflen];
    let ar = MatRef::new(a, m, k, 1, m as isize);
    let br = MatRef::new(b, k, n, 1, k as isize);
    let cm = MatMut::new(&mut c, m, n, rsc, csc);
    let req = Requantize {
        scale,
        zero_point: zp,
        bias,
    };
    gemm_i8_requant(ar, br, req, cm, par);
    c
}

/// The `u8`-output twin of [`run_requant_scale`]
fn run_requant_u8_scale(
    a: &[i8],
    b: &[i8],
    m: usize,
    k: usize,
    n: usize,
    scale: RequantScale<'_>,
    zp: i32,
    bias: Option<&[i32]>,
    rsc: isize,
    csc: isize,
    buflen: usize,
    par: Parallelism,
) -> Vec<u8> {
    let mut c = vec![0u8; buflen];
    let ar = MatRef::new(a, m, k, 1, m as isize);
    let br = MatRef::new(b, k, n, 1, k as isize);
    let cm = MatMut::new(&mut c, m, n, rsc, csc);
    let req = Requantize {
        scale,
        zero_point: zp,
        bias,
    };
    gemm_i8_requant_u8(ar, br, req, cm, par);
    c
}

/// Per-row scales against `ref_requant` / `ref_requant_u8` fed the per-row `scales[i]`, bit-exact
/// for both `i8` and `u8`, with and without bias. `m` is large enough for a full lane-run on
/// every ISA. The 2 C orientations exercise different `apply_store` branches (the orientation
/// swap fires whenever `|csc| < |rsc|`):
/// * column-major C (`rsc == 1`, `csc == m`): no swap, so the `PerRow` scale stays a driver-frame
///   `Row` scale, which `apply_store` cannot serve from a single vector register and instead
///   resolves through its per-lane scalar branch;
/// * row-major C (`rsc == n`, `csc == 1`, `n > 1`): the swap fires, turning the `PerRow` scale
///   into a driver-frame `Col` scale, constant across the lane-run, so it takes the single-scale
///   vector store instead
fn check_per_row(
    rng: &mut Rng,
    m: usize,
    k: usize,
    n: usize,
    zp_i8: i32,
    zp_u8: i32,
    has_bias: bool,
    row_major_c: bool,
    par: Parallelism,
    tag: &str,
) {
    let a = make_i8(rng, m * k);
    let b = make_i8(rng, k * n);
    let bias: Vec<i32> = if has_bias {
        (0..m)
            .map(|_| (rng.next_u64() % 2001) as i64 as i32 - 1000)
            .collect()
    } else {
        Vec::new()
    };
    // per-row scales: a spread of magnitudes, all finite and > 0
    let scales: Vec<f32> = (0..m)
        .map(|i| match i % 6 {
            0 => 0.003,
            1 => 0.5,
            2 => 1.0,
            3 => 7.25,
            4 => 0.0078125,
            _ => 0.1,
        })
        .collect();
    let (rsc, csc) = if row_major_c {
        (n as isize, 1isize)
    } else {
        (1isize, m as isize)
    };

    // exact i32 accumulator via gemm_i8, in the same (rsc, csc) layout
    let mut acc = vec![0i32; m * n];
    {
        let ar = MatRef::new(&a, m, k, 1, m as isize);
        let br = MatRef::new(&b, k, n, 1, k as isize);
        let cm = MatMut::new(&mut acc, m, n, rsc, csc);
        gemm_i8(1, ar, br, 0, cm, par);
    }

    let bias_opt = if has_bias {
        Some(bias.as_slice())
    } else {
        None
    };
    let ci8 = run_requant_scale(
        &a,
        &b,
        m,
        k,
        n,
        RequantScale::PerRow(&scales),
        zp_i8,
        bias_opt,
        rsc,
        csc,
        m * n,
        par,
    );
    let cu8 = run_requant_u8_scale(
        &a,
        &b,
        m,
        k,
        n,
        RequantScale::PerRow(&scales),
        zp_u8,
        bias_opt,
        rsc,
        csc,
        m * n,
        par,
    );

    for j in 0..n {
        for i in 0..m {
            let idx = (i as isize * rsc + j as isize * csc) as usize;
            let bterm = if has_bias { bias[i] } else { 0 };
            assert_eq!(
                ci8[idx],
                ref_requant(acc[idx], bterm, scales[i], zp_i8),
                "{tag} i8 per-row ({i},{j}) acc={} [m={m} k={k} n={n} row_major={row_major_c}]",
                acc[idx],
            );
            assert_eq!(
                cu8[idx],
                ref_requant_u8(i64::from(acc[idx]), bterm, scales[i], zp_u8),
                "{tag} u8 per-row ({i},{j}) acc={} [m={m} k={k} n={n} row_major={row_major_c}]",
                acc[idx],
            );
        }
    }
}

/// Per-row scales, both output types, both C orientations, with and without bias, serial and
/// parallel. Every `m` here exceeds the widest `i32` lane width, so full lane-runs occur on both
/// store paths
#[test]
fn requant_per_row_matrix() {
    let mut rng = Rng::new(0x00C0_FFEE);
    for &(m, k, n) in &[(48usize, 20usize, 19usize), (48, 300, 33), (64, 37, 9)] {
        for has_bias in [false, true] {
            for row_major in [false, true] {
                for par in [Parallelism::Serial, Parallelism::Rayon(8)] {
                    check_per_row(
                        &mut rng, m, k, n, -7, 30, has_bias, row_major, par, "per-row",
                    );
                }
            }
        }
    }
}

/// `PerTensor(s)` must be **bitwise** identical to `PerRow(&[s; m])` for any `s`: both feed the
/// same `f64` arithmetic in `KRequantize::apply`/`apply_store`, only the lookup differs. Swept
/// for `i8` and `u8`, both C orientations, both bias states, over a wide `s` range including the
/// `round_ne_f64` magnitude extremes `1e30`/`1e-30`. `m = 48` exceeds the widest `i32` lane
/// width, so full lane-runs occur on both store paths
#[test]
fn requant_per_tensor_eq_per_row_uniform() {
    let mut rng = Rng::new(0x5CA1_AB1E);
    let (m, k, n) = (48usize, 37usize, 20usize);
    let a = make_i8(&mut rng, m * k);
    let b = make_i8(&mut rng, k * n);
    let bias: Vec<i32> = (0..m).map(|i| i as i32 * 37 - 400).collect();
    for &s in &[0.003f32, 0.5, 1.0, 7.25, 1e30, 1e-30] {
        let scales = vec![s; m];
        for row_major in [false, true] {
            let (rsc, csc) = if row_major {
                (n as isize, 1isize)
            } else {
                (1isize, m as isize)
            };
            for has_bias in [false, true] {
                let bias_opt = if has_bias {
                    Some(bias.as_slice())
                } else {
                    None
                };
                let ct = run_requant_scale(
                    &a,
                    &b,
                    m,
                    k,
                    n,
                    RequantScale::PerTensor(s),
                    5,
                    bias_opt,
                    rsc,
                    csc,
                    m * n,
                    Parallelism::Serial,
                );
                let cr = run_requant_scale(
                    &a,
                    &b,
                    m,
                    k,
                    n,
                    RequantScale::PerRow(&scales),
                    5,
                    bias_opt,
                    rsc,
                    csc,
                    m * n,
                    Parallelism::Serial,
                );
                assert_eq!(
                    ct, cr,
                    "i8 PerTensor != PerRow[s; m] s={s} row_major={row_major} has_bias={has_bias}"
                );
                let ut = run_requant_u8_scale(
                    &a,
                    &b,
                    m,
                    k,
                    n,
                    RequantScale::PerTensor(s),
                    128,
                    bias_opt,
                    rsc,
                    csc,
                    m * n,
                    Parallelism::Serial,
                );
                let ur = run_requant_u8_scale(
                    &a,
                    &b,
                    m,
                    k,
                    n,
                    RequantScale::PerRow(&scales),
                    128,
                    bias_opt,
                    rsc,
                    csc,
                    m * n,
                    Parallelism::Serial,
                );
                assert_eq!(
                    ut, ur,
                    "u8 PerTensor != PerRow[s; m] s={s} row_major={row_major} has_bias={has_bias}"
                );
            }
        }
    }
}

/// Degenerate `k == 0` with per-row scales: `execute_int_requant` handles `k == 0` before the
/// orientation swap, so the fill runs in the user frame and `scales[i]`/`bias[i]` index by the
/// user's row `i` directly. Checked for both `i8` and `u8` against `ref_requant`/`ref_requant_u8`
#[test]
fn requant_per_row_degenerate_k0() {
    let (m, n) = (48usize, 10usize);
    let bias: Vec<i32> = (0..m).map(|i| i as i32 * 40 - 200).collect();
    let scales: Vec<f32> = (0..m).map(|i| 0.01 * (1 + i % 7) as f32).collect();
    let a: Vec<i8> = Vec::new();
    let b: Vec<i8> = Vec::new();
    let (zp_i8, zp_u8) = (7i32, 20i32);
    let ci8 = run_requant_scale(
        &a,
        &b,
        m,
        0,
        n,
        RequantScale::PerRow(&scales),
        zp_i8,
        Some(&bias),
        1,
        m as isize,
        m * n,
        Parallelism::Serial,
    );
    let cu8 = run_requant_u8_scale(
        &a,
        &b,
        m,
        0,
        n,
        RequantScale::PerRow(&scales),
        zp_u8,
        Some(&bias),
        1,
        m as isize,
        m * n,
        Parallelism::Serial,
    );
    for j in 0..n {
        for i in 0..m {
            assert_eq!(
                ci8[i + j * m],
                ref_requant(0, bias[i], scales[i], zp_i8),
                "i8 per-row degenerate ({i},{j})"
            );
            assert_eq!(
                cu8[i + j * m],
                ref_requant_u8(0, bias[i], scales[i], zp_u8),
                "u8 per-row degenerate ({i},{j})"
            );
        }
    }
}

// a PerRow scales slice whose length does not match A.rows must panic
#[test]
#[should_panic(expected = "scales length")]
fn requant_per_row_bad_len() {
    let a = vec![0i8; 16];
    let b = vec![0i8; 16];
    let mut c = vec![0i8; 16];
    let scales = vec![1.0f32; 3]; // != A.rows (4)
    let req = Requantize {
        scale: RequantScale::PerRow(&scales),
        zero_point: 0,
        bias: None,
    };
    gemm_i8_requant(
        MatRef::from_col_major(&a, 4, 4),
        MatRef::from_col_major(&b, 4, 4),
        req,
        MatMut::from_col_major(&mut c, 4, 4),
        Parallelism::Serial,
    );
}

// a non-finite per-row scale must panic
#[test]
#[should_panic(expected = "must be finite and > 0")]
fn requant_per_row_non_finite() {
    let a = vec![0i8; 16];
    let b = vec![0i8; 16];
    let mut c = vec![0i8; 16];
    let scales = vec![1.0f32, f32::NAN, 0.5, 2.0]; // 1 non-finite element
    let req = Requantize {
        scale: RequantScale::PerRow(&scales),
        zero_point: 0,
        bias: None,
    };
    gemm_i8_requant(
        MatRef::from_col_major(&a, 4, 4),
        MatRef::from_col_major(&b, 4, 4),
        req,
        MatMut::from_col_major(&mut c, 4, 4),
        Parallelism::Serial,
    );
}

// a non-positive per-row scale must panic
#[test]
#[should_panic(expected = "must be finite and > 0")]
fn requant_per_row_non_positive() {
    let a = vec![0i8; 16];
    let b = vec![0i8; 16];
    let mut c = vec![0i8; 16];
    let scales = vec![1.0f32, 0.5, -0.5, 2.0]; // 1 non-positive element
    let req = Requantize {
        scale: RequantScale::PerRow(&scales),
        zero_point: 0,
        bias: None,
    };
    gemm_i8_requant(
        MatRef::from_col_major(&a, 4, 4),
        MatRef::from_col_major(&b, 4, 4),
        req,
        MatMut::from_col_major(&mut c, 4, 4),
        Parallelism::Serial,
    );
}

// a PerRow scales slice aliasing C must panic before any element is touched
#[test]
#[should_panic(expected = "scales overlap C")]
fn requant_per_row_overlaps_c() {
    let a = vec![0i8; 16];
    let b = vec![0i8; 16];
    let mut buf = vec![0i8; 16]; // C (4x4, 16 bytes)
    // A scales slice built from a raw pointer into buf's storage: the borrow checker does not
    // tie its lifetime back to buf, so the later `&mut buf` still type-checks even though the 2
    // regions alias. 4 f32 = 16 bytes, exactly C's footprint. The overlap check panics before any
    // element is read, so the aliasing itself is never actually exercised
    let scales: &[f32] = unsafe { core::slice::from_raw_parts(buf.as_ptr() as *const f32, 4) };
    let req = Requantize {
        scale: RequantScale::PerRow(scales),
        zero_point: 0,
        bias: None,
    };
    gemm_i8_requant(
        MatRef::from_col_major(&a, 4, 4),
        MatRef::from_col_major(&b, 4, 4),
        req,
        MatMut::from_col_major(&mut buf, 4, 4),
        Parallelism::Serial,
    );
}
