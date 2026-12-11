[简体中文](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-nalgebra/README.zh-CN.md) | [English](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-nalgebra/README.md)

# gemmkit-nalgebra

[![CI](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml/badge.svg)](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml)
![nalgebra](https://img.shields.io/badge/nalgebra-0.35-blue)
![MSRV](https://img.shields.io/badge/Rust-1.89+-blue)

面向 [gemmkit](https://crates.io/crates/gemmkit) GEMM 引擎的零拷贝 [nalgebra](https://crates.io/crates/nalgebra)适配器。
每个入口都接受 `&Matrix<T, R, C, S>`，存储类型 `S: RawStorage<T, R, C>` 可以是任意实现，因此 `DMatrix`、静态的 `SMatrix` 以及各种视图类型都能使用。
列主序（nalgebra 的自然布局）、行主序以及一般步长的视图都无需拷贝即可工作。

除了 `gemm` 和 `dot`，gemmkit-nalgebra 还提供：

- 预打包操作数
- 批量 GEMM（`gemm_batched`），接收 `(&A, &B)` 输入切片与 `&mut C` 输出切片。
- 融合尾部运算（`epilogue` feature）

## 用法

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

`dot` 把 `A*B` 写入一个新分配的矩阵并返回。`gemm(alpha, a, b, beta, c, par)` 原地计算 `C <- alpha*A*B + beta*C`。

## Feature 说明

每个 feature 都转发到 `gemmkit` 的同名 feature。

| Feature | 默认 | 作用 |
| --- | --- | --- |
| `parallel` | 是 | rayon 多线程。 |
| `wasm_threads` | 否 | 在 `wasm32-wasip1-threads` 目标上启用 rayon 并行（隐含开启 `parallel`）。 |
| `complex` | 否 | `Complex<f32>`/`Complex<f64>` 复数 GEMM，支持对 A 或 B 的可选共轭。 |
| `half` | 否 | 以 `f32` 累加的 `f16`/`bf16` 混合精度 GEMM。 |
| `int8` | 否 | `i8` 到 `i32` 的整数 GEMM。 |
| `epilogue` | 否 | 融合尾部运算。 |

## 支持的元素类型

| 元素类型 | Feature | 计算 | 入口 |
| --- | --- | --- | --- |
| `f32`、`f64` | 内置 | `C <- alpha*A*B + beta*C` | `gemm`、`dot`、`gemm_fused`、`gemm_map` |
| `f16`、`bf16` | `half` | 同上，输入即输出类型，以 `f32` 累加 | `gemm`、`dot`、`gemm_fused` |
| `i8` | `int8` | `i8 * i8 -> i32` | `gemm_i8`、`dot_i8` |
| `i8`（重量化） | `int8` + `epilogue` | `i8 * i8 ->` `i8` 或 `u8` | `gemm_i8_requant`、`gemm_i8_requant_u8` |
| `Complex<f32>`、`Complex<f64>` | `complex` | 同上，可选 `conj(A)` / `conj(B)` | `gemm_cplx`、`dot_cplx` |
| `Complex<f32>`、`Complex<f64>`（融合） | `complex` + `epilogue` | 同上，外加融合的偏置（不含激活） | `gemm_cplx_fused` |

## 文档

- [`gemmkit-nalgebra` 指南](https://someb1oody.github.io/gemmkit/zh-Hans/gemmkit-nalgebra/在nalgebra中使用gemmkit.html)
- [docs.rs API 参考](https://docs.rs/gemmkit-nalgebra)

## 相关 crate

- [gemmkit](https://crates.io/crates/gemmkit)：核心 GEMM 引擎。
- [gemmkit-ndarray](https://crates.io/crates/gemmkit-ndarray)：面向 `ndarray` 矩阵视图的零拷贝适配器。
- [gemmkit-faer](https://crates.io/crates/gemmkit-faer)：面向 `faer` 矩阵视图的零拷贝适配器。
- [gemmkit-tune](https://crates.io/crates/gemmkit-tune)：安装期自动调优器程序。

## 许可协议

采用 [MIT](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-MIT) 或 [Apache-2.0](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-APACHE) 双许可。
