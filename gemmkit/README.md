[简体中文](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit/README.zh-CN.md) | [English](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit/README.md)

# gemmkit

[![CI](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml/badge.svg)](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml)
![MSRV](https://img.shields.io/badge/Rust-1.89+-blue)

gemmkit is a general matrix multiply (GEMM) engine. 
It computes `C <- alpha*A*B + beta*C` for f32 and f64 over strided `&[T]` views. 
It has no dependency on any matrix library (see [Related crates](#related-crates) for adapters for different matrix libraries). 
gemmkit selects the best available instruction set at runtime. 
A portable scalar path covers a target with no vector backend.

Beyond the plain product, gemmkit provides:

- Prepacked operands
- Batched GEMM (`gemm_batched`) over an array of independent problems.
- Fused epilogues (`epilogue` feature)
- Automatic special paths for bandwidth-bound shapes (gemv, small-k, and small m,n).
- rayon parallelism, with results reproducible for a fixed input and a fixed configuration on the same machine.
- `no_std` operation when the default features are off (needs only `core` and `alloc`).

## Usage

```toml
[dependencies]
gemmkit = "0.1"
```

```rust
use gemmkit::{gemm, MatMut, MatRef, Parallelism};

fn main() {
    // A 2x3 times a 3x2, both row-major, into a 2x2 result
    let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b: Vec<f32> = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut c: Vec<f32> = vec![0.0; 4];
    gemm(
        1.0,
        MatRef::from_row_major(&a, 2, 3),
        MatRef::from_row_major(&b, 3, 2),
        0.0,
        MatMut::from_row_major(&mut c, 2, 2),
        Parallelism::Serial,
    );
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
}
```

## Feature flags

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | Yes | Runtime CPU-feature and cache detection, the `GEMMKIT_REQUIRE_ISA` and `GEMMKIT_*` tuning knobs, and the thread-local workspace pool. |
| `parallel` | Yes | rayon multithreading (implies `std`). |
| `wasm_threads` | No | rayon parallelism on the `wasm32-wasip1-threads` target (implies `parallel`). |
| `complex` | No | c32/c64 complex GEMM with optional conjugation of A or B. It pulls in `num-complex`. |
| `half` | No | f16/bf16 mixed-precision GEMM with f32 accumulation. It pulls in `half`. |
| `int8` | No | i8 to i32 integer GEMM. Arithmetic wraps on overflow. |
| `epilogue` | No | Fused epilogues.|

## Supported element types and backends

| Element type | Feature | Computes | Entry points | ISA acceleration |
| --- | --- | --- | --- | --- |
| `f32`, `f64` | built-in | `C <- alpha*A*B + beta*C` | `gemm`, `gemm_fused`, `gemm_map` | FMA, AVX-512F, NEON, simd128, scalar |
| `f16`, `bf16` | `half` | same, output type in, f32 accumulate | `gemm`, `gemm_fused` | bf16 uses the AVX-512 BF16 dot. f16 and every fallback widen to f32 |
| `i8` | `int8` | `i8 * i8 -> i32` | `gemm_i8` | AVX-512 VNNI dot, else a generic widen |
| `i8` (requantized) | `int8` + `epilogue` | `i8 * i8 ->` `i8` or `u8` | `gemm_i8_requant`, `gemm_i8_requant_u8` | as `int8`, plus a fused integer requantize |
| `c32`, `c64` | `complex` | same, with optional `conj(A)` / `conj(B)` | `gemm_cplx` | split real/imag over FMA, AVX-512F, NEON, simd128, scalar |
| `c32`, `c64` (fused) | `complex` + `epilogue` | same, plus a fused bias (no activation) | `gemm_cplx_fused` | as `complex`, plus a fused bias |

`c32` / `c64` are `num_complex::Complex<f32>` / `Complex<f64>`.

## Documentation

- [`gemmkit` User Guide](https://someb1oody.github.io/gemmkit/en/gemmkit-guide/Getting_Started.html)
- [docs.rs API reference](https://docs.rs/gemmkit)

## Related crates

- [gemmkit-ndarray](https://crates.io/crates/gemmkit-ndarray): zero-copy adapter over `ndarray` matrix views.
- [gemmkit-nalgebra](https://crates.io/crates/gemmkit-nalgebra): zero-copy adapter over `nalgebra` matrix views.
- [gemmkit-faer](https://crates.io/crates/gemmkit-faer): zero-copy adapter over`faer` matrix views.
- [gemmkit-tune](https://crates.io/crates/gemmkit-tune): install-time autotuner binary.

## License

Licensed under either of [MIT](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-APACHE).
