[简体中文](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit/README.zh-CN.md) | [English](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit/README.md)

# gemmkit

[![CI](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml/badge.svg)](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml)
![MSRV](https://img.shields.io/badge/Rust-1.89+-blue)

gemmkit 是一个通用矩阵乘法（GEMM）引擎。
它在带步长（stride）的 `&[T]` 视图上为 f32 和 f64 计算 `C <- alpha*A*B + beta*C`。
它不依赖任何矩阵库（面向各矩阵库的适配器见[相关 crate](#相关-crate)）。
gemmkit 在运行时选择当前可用的最优指令集。
可移植的标量路径覆盖没有向量后端的目标平台。

除了基本的矩阵乘积，gemmkit 还提供：

- 预打包操作数
- 批量 GEMM（`gemm_batched`），在一组彼此独立的问题上执行。
- 融合尾部运算（`epilogue` feature）
- 针对带宽受限形状（gemv、小 k 以及小 m,n）的自动特殊路径。
- 基于 rayon 的并行，只要在同一台机器上输入与配置固定，结果就可复现。
- 关闭默认 feature 后可在 `no_std` 下运行（仅需 `core` 和 `alloc`）。

## 用法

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

## Feature 说明

| Feature | 默认 | 作用 |
| --- | --- | --- |
| `std` | 是 | 运行时 CPU 特性与缓存检测、`GEMMKIT_REQUIRE_ISA` 及各项 `GEMMKIT_*` 调优旋钮，以及线程局部的工作区池。 |
| `parallel` | 是 | rayon 多线程（隐含开启 `std`）。 |
| `wasm_threads` | 否 | 在 `wasm32-wasip1-threads` 目标上启用 rayon 并行（隐含开启 `parallel`）。 |
| `complex` | 否 | c32/c64 复数 GEMM，支持对 A 或 B 的可选共轭。引入 `num-complex` 依赖。 |
| `half` | 否 | 以 f32 累加的 f16/bf16 混合精度 GEMM。引入 `half` 依赖。 |
| `int8` | 否 | i8 到 i32 的整数 GEMM。算术在溢出时回绕。 |
| `epilogue` | 否 | 融合尾部运算。 |

## 支持的元素类型与后端

| 元素类型 | Feature | 计算 | 入口 | ISA 加速 |
| --- | --- | --- | --- | --- |
| `f32`、`f64` | 内置 | `C <- alpha*A*B + beta*C` | `gemm`、`gemm_fused`、`gemm_map` | FMA、AVX-512F、NEON、simd128、标量 |
| `f16`、`bf16` | `half` | 同上，输入即输出类型，以 f32 累加 | `gemm`、`gemm_fused` | bf16 走 AVX-512 BF16 点积。f16 及所有回退路径都先加宽到 f32 |
| `i8` | `int8` | `i8 * i8 -> i32` | `gemm_i8` | AVX-512 VNNI 点积，否则通用加宽 |
| `i8`（重量化） | `int8` + `epilogue` | `i8 * i8 ->` `i8` 或 `u8` | `gemm_i8_requant`、`gemm_i8_requant_u8` | 同 `int8`，外加一趟融合的整数重量化 |
| `c32`、`c64` | `complex` | 同上，可选 `conj(A)` / `conj(B)` | `gemm_cplx` | 实部/虚部拆分，走 FMA、AVX-512F、NEON、simd128、标量 |
| `c32`、`c64`（融合） | `complex` + `epilogue` | 同上，外加融合的偏置（不含激活） | `gemm_cplx_fused` | 同 `complex`，外加融合的偏置 |

`c32` / `c64` 即 `num_complex::Complex<f32>` / `Complex<f64>`。

## 文档

- [`gemmkit` 使用指南](https://someb1oody.github.io/gemmkit/zh-Hans/gemmkit-guide/快速上手.html)
- [docs.rs API 参考](https://docs.rs/gemmkit)

## 相关 crate

- [gemmkit-ndarray](https://crates.io/crates/gemmkit-ndarray)：面向 `ndarray` 矩阵视图的零拷贝适配器。
- [gemmkit-nalgebra](https://crates.io/crates/gemmkit-nalgebra)：面向 `nalgebra` 矩阵视图的零拷贝适配器。
- [gemmkit-faer](https://crates.io/crates/gemmkit-faer)：面向 `faer` 矩阵视图的零拷贝适配器。
- [gemmkit-tune](https://crates.io/crates/gemmkit-tune)：安装期自动调优器程序。

## 许可协议

采用 [MIT](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-MIT) 或 [Apache-2.0](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-APACHE) 双许可。
