[简体中文](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-faer/README.zh-CN.md) | [English](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-faer/README.md)

# gemmkit-faer

[![CI](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml/badge.svg)](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml)
![faer](https://img.shields.io/badge/faer-0.24-blue)
![MSRV](https://img.shields.io/badge/Rust-1.89+-blue)

Zero-copy adapter over [faer](https://crates.io/crates/faer) for the [gemmkit](https://crates.io/crates/gemmkit) GEMM engine.
Each entry accepts faer's view types: `MatRef<'_, T>` for the inputs and `MatMut<'_, T>` for the output.
Column-major (faer's natural layout), transposed, sub-matrix, and reversed (negative-stride) views all work without copying.

Beyond `gemm` and `dot`, gemmkit-faer provides:

- Prepacked operands
- Batched GEMM (`gemm_batched`) over a slice of `(A, B)` `MatRef` inputs and a slice of `MatMut` outputs.
- Fused epilogues (`epilogue` feature)

## Usage

```toml
[dependencies]
gemmkit-faer = "0.1"
faer = "0.24"
```

```rust
use faer::Mat;

fn main() {
    let a = Mat::from_fn(2, 2, |i, j| [[1.0_f32, 2.0], [3.0, 4.0]][i][j]);
    let b = Mat::from_fn(2, 2, |i, j| [[5.0_f32, 6.0], [7.0, 8.0]][i][j]);
    let c = gemmkit_faer::dot(a.as_dyn_stride(), b.as_dyn_stride());
    assert_eq!(c[(0, 0)], 19.0);
    assert_eq!(c[(1, 1)], 50.0);
}
```

`dot` returns `A*B` in a fresh matrix. `gemm(alpha, a, b, beta, c, par)` computes `C <- alpha*A*B + beta*C` in place.

## Feature flags

Each flag forwards to the same-named `gemmkit` feature.

| Feature | Default | Effect |
| --- | --- | --- |
| `parallel` | Yes | rayon multithreading. |
| `wasm_threads` | No | rayon parallelism on the `wasm32-wasip1-threads` target (implies `parallel`). |
| `complex` | No | `c32`/`c64` complex GEMM with optional conjugation of A or B. |
| `half` | No | `f16`/`bf16` mixed-precision GEMM with `f32` accumulation. |
| `int8` | No | `i8` to `i32` integer GEMM. |
| `epilogue` | No | Fused epilogues. |

## Supported element types

| Element type | Feature | Computes | Entry points |
| --- | --- | --- | --- |
| `f32`, `f64` | built-in | `C <- alpha*A*B + beta*C` | `gemm`, `dot`, `gemm_fused`, `gemm_map` |
| `f16`, `bf16` | `half` | same, output type in, `f32` accumulate | `gemm`, `dot`, `gemm_fused` |
| `i8` | `int8` | `i8 * i8 -> i32` | `gemm_i8`, `dot_i8` |
| `i8` (requantized) | `int8` + `epilogue` | `i8 * i8 ->` `i8` or `u8` | `gemm_i8_requant`, `gemm_i8_requant_u8` |
| `c32`, `c64` | `complex` | same, optional `conj(A)` / `conj(B)` | `gemm_cplx`, `dot_cplx` |
| `c32`, `c64` (fused) | `complex` + `epilogue` | same, plus a fused bias (no activation) | `gemm_cplx_fused` |

## Documentation

- [`gemmkit-faer` Guide](https://someb1oody.github.io/gemmkit/en/gemmkit-faer/Using_gemmkit_with_faer.html)
- [docs.rs API reference](https://docs.rs/gemmkit-faer)

## Related crates

- [gemmkit](https://crates.io/crates/gemmkit): the core GEMM engine.
- [gemmkit-ndarray](https://crates.io/crates/gemmkit-ndarray): zero-copy adapter over `ndarray` matrix views.
- [gemmkit-nalgebra](https://crates.io/crates/gemmkit-nalgebra): zero-copy adapter over `nalgebra` matrix views.
- [gemmkit-tune](https://crates.io/crates/gemmkit-tune): install-time autotuner binary.

## License

Licensed under either of [MIT](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-APACHE).
