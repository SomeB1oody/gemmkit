[简体中文](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-nalgebra/README.zh-CN.md) | [English](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-nalgebra/README.md)

# gemmkit-nalgebra

[![CI](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml/badge.svg)](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml)
![nalgebra](https://img.shields.io/badge/nalgebra-0.35-blue)
![MSRV](https://img.shields.io/badge/Rust-1.89+-blue)

Zero-copy adapter over [nalgebra](https://crates.io/crates/nalgebra) for the [gemmkit](https://crates.io/crates/gemmkit) GEMM engine.
Each entry accepts `&Matrix<T, R, C, S>` for any storage `S: RawStorage<T, R, C>`, so `DMatrix`, static `SMatrix`, and every view type work.
Column-major (nalgebra's natural layout), row-major, and general-stride views all work without copying.

Beyond `gemm` and `dot`, gemmkit-nalgebra provides:

- Prepacked operands
- Batched GEMM (`gemm_batched`) over a slice of `(&A, &B)` inputs and a slice of `&mut C` outputs.
- Fused epilogues (`epilogue` feature)

## Usage

```toml
[dependencies]
gemmkit-nalgebra = "0.1"
nalgebra = "0.35"
```

```rust
use nalgebra::DMatrix;

fn main() {
    let a = DMatrix::from_row_slice(2, 2, &[1.0_f32, 2.0, 3.0, 4.0]);
    let b = DMatrix::from_row_slice(2, 2, &[5.0_f32, 6.0, 7.0, 8.0]);
    let c = gemmkit_nalgebra::dot(&a, &b);
    assert_eq!(c, DMatrix::from_row_slice(2, 2, &[19.0, 22.0, 43.0, 50.0]));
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
| `f32`, `f64` | built-in | `C <- alpha*A*B + beta*C` | `gemm`, `dot`, `gemm_fused`, `gemm_map` |
| `f16`, `bf16` | `half` | same, output type in, `f32` accumulate | `gemm`, `dot`, `gemm_fused` |
| `i8` | `int8` | `i8 * i8 -> i32` | `gemm_i8`, `dot_i8` |
| `i8` (requantized) | `int8` + `epilogue` | `i8 * i8 ->` `i8` or `u8` | `gemm_i8_requant`, `gemm_i8_requant_u8` |
| `Complex<f32>`, `Complex<f64>` | `complex` | same, optional `conj(A)` / `conj(B)` | `gemm_cplx`, `dot_cplx` |
| `Complex<f32>`, `Complex<f64>` (fused) | `complex` + `epilogue` | same, plus a fused bias (no activation) | `gemm_cplx_fused` |

## Documentation

- [`gemmkit-nalgebra` Guide](https://someb1oody.github.io/gemmkit/en/gemmkit-nalgebra/Using_gemmkit_with_nalgebra.html)
- [docs.rs API reference](https://docs.rs/gemmkit-nalgebra)

## Related crates

- [gemmkit](https://crates.io/crates/gemmkit): the core GEMM engine.
- [gemmkit-ndarray](https://crates.io/crates/gemmkit-ndarray): zero-copy adapter over `ndarray` matrix views.
- [gemmkit-faer](https://crates.io/crates/gemmkit-faer): zero-copy adapter over `faer` matrix views.
- [gemmkit-tune](https://crates.io/crates/gemmkit-tune): install-time autotuner binary.

## License

Licensed under either of [MIT](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-APACHE).
