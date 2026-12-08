[简体中文](https://github.com/SomeB1oody/gemmkit/blob/main/README.zh-CN.md) | [English](https://github.com/SomeB1oody/gemmkit/blob/main/README.md)

# gemmkit

[![CI](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml/badge.svg)](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/gemmkit.svg)](https://crates.io/crates/gemmkit)
[![docs.rs](https://img.shields.io/docsrs/gemmkit)](https://docs.rs/gemmkit)

gemmkit is a pure-Rust workspace for GEMM (general matrix multiply).
It computes `C <- alpha*A*B + beta*C` over strided views or raw pointers. It picks the best available instruction set at runtime.

Beyond plain GEMM, gemmkit offers:

- fused epilogues: bias, activation, `i8`/`u8` requantization, and a user per-element map
- prepacked-operand reuse for fixed-weight inner loops
- batched GEMM
- automatic bandwidth-bound paths for matrix-vector products and small shapes

## Crates

| Crate                                                         | Description                                                                                                               |
|---------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| [gemmkit](https://crates.io/crates/gemmkit)                   | Core GEMM engine: strided-view and raw-pointer entry points, runtime ISA dispatch, `no_std` support                       |
| [gemmkit-ndarray](https://crates.io/crates/gemmkit-ndarray)   | Zero-copy adapter over `ndarray` matrix views                                                                             |
| [gemmkit-nalgebra](https://crates.io/crates/gemmkit-nalgebra) | Zero-copy adapter over `nalgebra` matrix views                                                                            |
| [gemmkit-faer](https://crates.io/crates/gemmkit-faer)         | Zero-copy adapter over `faer` matrix views                                                                                |
| [gemmkit-tune](https://crates.io/crates/gemmkit-tune)         | Install-time autotuner binary: sweeps the runtime knobs on the target machine and emits a `GEMMKIT_*` environment profile |

## Element types

| Family        | Feature    | Accumulator  |
|---------------|------------|--------------|
| `f32`, `f64`  | (built in) | same type    |
| `f16`, `bf16` | `half`     | `f32`        |
| `i8 -> i32`   | `int8`     | `i32`        |
| `c32`, `c64`  | `complex`  | same type    |

## Backends

gemmkit selects a backend at runtime. The `GEMMKIT_REQUIRE_ISA` environment variable pins or forbids one.

| Backend  | Target  | Notes                                                                           |
|----------|---------|---------------------------------------------------------------------------------|
| Scalar   | any     | Portable fallback, no target features required                                  |
| FMA      | x86-64  |                                                                                 |
| AVX-512F | x86-64  | AVX-512 VNNI (`vpdpbusd`) for `int8`, AVX-512 BF16 (`vdpbf16ps`) for `bf16`     |
| NEON     | aarch64 |                                                                                 |
| simd128  | wasm32  | Compile-time feature detection                                                  |

## Features

| Feature        | Default | Effect                                                                            |
|----------------|---------|-----------------------------------------------------------------------------------|
| `std`          | Yes     | Runtime detection and environment knobs. With it off, the crate is `no_std`       |
| `parallel`     | Yes     | rayon multithreading (implies `std`)                                              |
| `wasm_threads` | No      | Parallelism on the `wasm32-wasip1-threads` target (implies `parallel`)            |
| `half`         | No      | `f16`/`bf16` GEMM                                                                 |
| `int8`         | No      | `i8 -> i32` GEMM                                                                  |
| `complex`      | No      | `c32`/`c64` GEMM                                                                  |
| `epilogue`     | No      | Fused bias and activation, `i8`/`u8` requantization, and the user per-element map |

## Documentation

- [`gemmkit` User Guide](https://someb1oody.github.io/gemmkit/en/)
- [docs.rs API reference](https://docs.rs/gemmkit)

## License

Licensed under either of [MIT](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-APACHE).
