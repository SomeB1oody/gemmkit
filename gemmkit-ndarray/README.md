[简体中文](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-ndarray/README.zh-CN.md) | [English](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-ndarray/README.md)

# gemmkit-ndarray

[![CI](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml/badge.svg)](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml)
![ndarray](https://img.shields.io/badge/ndarray-0.17.1+-blue)
![MSRV](https://img.shields.io/badge/Rust-1.89+-blue)

Zero-copy adapter over [ndarray](https://crates.io/crates/ndarray) for the [gemmkit](https://crates.io/crates/gemmkit) GEMM engine.
Each entry accepts `&ArrayBase<S, Ix2>` for any storage `S: Data`, so both `ArrayView2` and `&Array2` work.
C-order, F-order, general-stride, and reversed (negative-stride) views all work without copying.

Beyond `gemm` and `dot`, gemmkit-ndarray provides:

- Prepacked operands
- Batched GEMM (`gemm_batched`) over ndarray's rank-3 array (`Ix3`, batch on axis 0).
- Fused epilogues (`epilogue` feature)

## Usage

```toml
[dependencies]
gemmkit-ndarray = "0.1"
ndarray = "0.17.1"
```

```rust
use ndarray::array;

fn main() {
    let a = array![[1.0_f32, 2.0], [3.0, 4.0]];
    let b = array![[5.0_f32, 6.0], [7.0, 8.0]];
    let c = gemmkit_ndarray::dot(&a, &b);
    assert_eq!(c, array![[19.0, 22.0], [43.0, 50.0]]);
}
```

`dot` returns `A*B` in a fresh matrix. `gemm(alpha, a, b, beta, c, par)` computes `C <- alpha*A*B + beta*C` in place.

## Feature flags

Each flag forwards to the same-named `gemmkit` feature.

| Feature | Default | Effect |
| --- | --- | --- |
| `parallel` | Yes | rayon multithreading. |
| `wasm_threads` | No | rayon parallelism on the `wasm32-wasip1-threads` target (implies `parallel`). |
| `complex` | No | `Complex<f32>`/`Complex<f64>` complex GEMM with optional conjugation of A or B. |
| `half` | No | `f16`/`bf16` mixed-precision GEMM with `f32` accumulation. |
| `int8` | No | `i8` to `i32` integer GEMM. |
| `epilogue` | No | Fused epilogues. |

## Supported element types

| Element type | Feature | Computes | Entry points |
| --- | --- | --- | --- |
| `f32`, `f64` | built-in | `C <- alpha*A*B + beta*C` | `gemm`, `dot`, `gemm_fused`, `gemm_map`, `gemm_batched` |
| `f16`, `bf16` | `half` | same, output type in, `f32` accumulate | `gemm`, `dot`, `gemm_fused` |
| `i8` | `int8` | `i8 * i8 -> i32` | `gemm_i8`, `dot_i8` |
| `i8` (requantized) | `int8` + `epilogue` | `i8 * i8 ->` `i8` or `u8` | `gemm_i8_requant`, `gemm_i8_requant_u8` |
| `Complex<f32>`, `Complex<f64>` | `complex` | same, optional `conj(A)` / `conj(B)` | `gemm_cplx`, `dot_cplx` |
| `Complex<f32>`, `Complex<f64>` (fused) | `complex` + `epilogue` | same, plus a fused bias (no activation) | `gemm_cplx_fused` |

## Documentation

- [`gemmkit-ndarray` Guide](https://someb1oody.github.io/gemmkit/en/gemmkit-ndarray/Using_gemmkit_with_ndarray.html)
- [docs.rs API reference](https://docs.rs/gemmkit-ndarray)

## Related crates

- [gemmkit](https://crates.io/crates/gemmkit): the core GEMM engine.
- [gemmkit-nalgebra](https://crates.io/crates/gemmkit-nalgebra): zero-copy adapter over `nalgebra` matrix views.
- [gemmkit-faer](https://crates.io/crates/gemmkit-faer): zero-copy adapter over `faer` matrix views.
- [gemmkit-tune](https://crates.io/crates/gemmkit-tune): install-time autotuner binary.

## License

Licensed under either of [MIT](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-APACHE).
