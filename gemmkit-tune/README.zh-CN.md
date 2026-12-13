[简体中文](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-tune/README.zh-CN.md) | [English](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-tune/README.md)

# gemmkit-tune

[![CI](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml/badge.svg)](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml)
![MSRV](https://img.shields.io/badge/Rust-1.89+-blue)

gemmkit-tune 是 [gemmkit](https://crates.io/crates/gemmkit) GEMM 引擎的安装期自动调优器。
它扫描 gemmkit 的各项运行时 `GEMMKIT_*` 调优旋钮，并写出一份由 `export GEMMKIT_*=...` 行组成的 shell 配置文件。
在启动 gemmkit 程序之前 source 这份配置，即可针对当前主机重新调优，无需重新构建。
请在实际运行应用的机器上运行它，而不是放在 `build.rs` 里。

## 用法

```sh
cargo install gemmkit-tune
gemmkit-tune
```

它会在当前目录写入一个 `gemmkit-tune.env` 文件。在启动应用的 shell 中 source 它：

```sh
source gemmkit-tune.env
./your-gemmkit-app
```

运行之前，先清空调优所在 shell 中的所有 `GEMMKIT_*` 变量。它们会影响测得的基准。

## 选项

| 标志 | 默认 | 作用 |
| --- | --- | --- |
| `--threads <n>` | 可用并行度 | 按该工作线程数进行调优。 |
| `--time-budget <dur>` | 无 | 限制扫描时长并相应放粗测量精度。可写成 `30s`、`2m`、`1h`，或直接给出秒数。 |
| `--large-matrices <GiB>` | 关闭 | 额外探测内存开销较大的旋钮（`GEMMKIT_K_STREAM_MAX`、`GEMMKIT_SHARED_LHS_MNK`），不超过给定的 GiB 预算。 |
| `--out <path>` | `gemmkit-tune.env` | 输出配置文件的路径。 |
| `--dry-run` | 关闭 | 只打印报告，不写出配置文件。 |
| `-h`、`--help` | | 打印用法说明。 |

## 文档

- [`gemmkit-tune` 指南](https://someb1oody.github.io/gemmkit/zh-Hans/gemmkit-tune/使用gemmkit-tune调优.html)

## 相关 crate

- [gemmkit](https://crates.io/crates/gemmkit)：核心 GEMM 引擎。
- [gemmkit-ndarray](https://crates.io/crates/gemmkit-ndarray)：面向 `ndarray` 矩阵视图的零拷贝适配器。
- [gemmkit-nalgebra](https://crates.io/crates/gemmkit-nalgebra)：面向 `nalgebra` 矩阵视图的零拷贝适配器。
- [gemmkit-faer](https://crates.io/crates/gemmkit-faer)：面向 `faer` 矩阵视图的零拷贝适配器。

## 许可协议

采用 [MIT](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-MIT) 或 [Apache-2.0](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-APACHE) 双许可。
