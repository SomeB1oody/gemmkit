[简体中文](https://github.com/SomeB1oody/gemmkit/blob/main/README.zh-CN.md) | [English](https://github.com/SomeB1oody/gemmkit/blob/main/README.md)

# gemmkit

[![CI](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml/badge.svg)](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/gemmkit.svg)](https://crates.io/crates/gemmkit)
[![docs.rs](https://img.shields.io/docsrs/gemmkit)](https://docs.rs/gemmkit)

gemmkit 是一个纯 Rust 实现的通用矩阵乘法（GEMM）工作空间。
它在带步长（stride）的视图或裸指针上计算 `C <- alpha*A*B + beta*C`。它会在运行时选择当前可用的最优指令集。

除了普通的矩阵乘法，gemmkit 还提供：

- 融合尾部运算（fused epilogue）：偏置、激活、`i8`/`u8` 重量化，以及用户自定义的逐元素映射
- 面向定权重内层循环的预打包操作数复用
- 批量 GEMM
- 针对矩阵-向量乘和小尺寸问题的自动带宽受限路径

## Crates

| Crate                                                         | 说明                                                                                  |
|---------------------------------------------------------------|---------------------------------------------------------------------------------------|
| [gemmkit](https://crates.io/crates/gemmkit)                   | 核心 GEMM 引擎：步长视图与裸指针入口、运行时 ISA 分发、`no_std` 支持                  |
| [gemmkit-ndarray](https://crates.io/crates/gemmkit-ndarray)   | 面向 `ndarray` 矩阵视图的零拷贝适配器                                                 |
| [gemmkit-nalgebra](https://crates.io/crates/gemmkit-nalgebra) | 面向 `nalgebra` 矩阵视图的零拷贝适配器                                                |
| [gemmkit-faer](https://crates.io/crates/gemmkit-faer)         | 面向 `faer` 矩阵视图的零拷贝适配器                                                    |
| [gemmkit-tune](https://crates.io/crates/gemmkit-tune)         | 安装期自动调优器程序：在目标机器上扫描运行时旋钮，并输出一份 `GEMMKIT_*` 环境变量配置 |

## 元素类型

| 类型族        | Feature   | 累加器   |
|---------------|-----------|----------|
| `f32`, `f64`  | （内置）  | 同类型   |
| `f16`, `bf16` | `half`    | `f32`    |
| `i8 -> i32`   | `int8`    | `i32`    |
| `c32`, `c64`  | `complex` | 同类型   |

## 后端

gemmkit 在运行时选择后端。`GEMMKIT_REQUIRE_ISA` 环境变量可以锁定或禁用某个后端。

| 后端     | 目标平台 | 说明                                                                          |
|----------|----------|-------------------------------------------------------------------------------|
| 标量     | 任意     | 可移植的回退路径，不要求任何目标特性                                          |
| FMA      | x86-64   |                                                                               |
| AVX-512F | x86-64   | `int8` 使用 AVX-512 VNNI（`vpdpbusd`），`bf16` 使用 AVX-512 BF16（`vdpbf16ps`） |
| NEON     | aarch64  |                                                                               |
| simd128  | wasm32   | 编译期特性检测                                                                |

## Feature

| Feature        | 默认 | 作用                                                             |
|----------------|------|------------------------------------------------------------------|
| `std`          | 是   | 运行时检测与环境变量旋钮。关闭后 crate 为 `no_std`               |
| `parallel`     | 是   | rayon 多线程（隐含 `std`）                                       |
| `wasm_threads` | 否   | `wasm32-wasip1-threads` 目标上的并行（隐含 `parallel`）          |
| `half`         | 否   | `f16`/`bf16` GEMM                                                |
| `int8`         | 否   | `i8 -> i32` GEMM                                                 |
| `complex`      | 否   | `c32`/`c64` GEMM                                                 |
| `epilogue`     | 否   | 融合的偏置与激活、`i8`/`u8` 重量化，以及用户自定义的逐元素映射   |

## 文档

- [`gemmkit` 使用指南](https://someb1oody.github.io/gemmkit/zh-Hans/)
- [docs.rs API 参考](https://docs.rs/gemmkit)

## 许可协议

采用 [MIT](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-MIT) 或 [Apache-2.0](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-APACHE)。
