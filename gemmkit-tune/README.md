[简体中文](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-tune/README.zh-CN.md) | [English](https://github.com/SomeB1oody/gemmkit/blob/main/gemmkit-tune/README.md)

# gemmkit-tune

[![CI](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml/badge.svg)](https://github.com/SomeB1oody/gemmkit/actions/workflows/ci.yml)
![MSRV](https://img.shields.io/badge/Rust-1.89+-blue)

gemmkit-tune is an install-time autotuner for the [gemmkit](https://crates.io/crates/gemmkit) GEMM engine.
It sweeps gemmkit's runtime `GEMMKIT_*` tuning knobs and writes a shell profile of `export GEMMKIT_*=...` lines.
Source that profile before you launch your gemmkit binary, to retune it for the host with no rebuild.
Run it on the machine that will run your application, not in a `build.rs`.

## Usage

```sh
cargo install gemmkit-tune
gemmkit-tune
```

This writes a `gemmkit-tune.env` file in the current directory. Source it in the shell that launches your application:

```sh
source gemmkit-tune.env
./your-gemmkit-app
```

Unset any `GEMMKIT_*` variables in the tuning shell before you run it. They influence the measured baseline.

## Options

| Flag | Default | Effect |
| --- | --- | --- |
| `--threads <n>` | available parallelism | Tune for this worker count. |
| `--time-budget <dur>` | none | Cap the sweep and coarsen measurements to fit. Takes `30s`, `2m`, `1h`, or a bare number of seconds. |
| `--large-matrices <GiB>` | off | Also probe the memory-heavy knobs (`GEMMKIT_K_STREAM_MAX`, `GEMMKIT_SHARED_LHS_MNK`), within the given GiB budget. |
| `--out <path>` | `gemmkit-tune.env` | Output profile path. |
| `--dry-run` | off | Print the report only, do not write a profile. |
| `-h`, `--help` | | Print usage. |

## Documentation

- [`gemmkit-tune` Guide](https://someb1oody.github.io/gemmkit/en/gemmkit-tune/Tuning_with_gemmkit-tune.html)

## Related crates

- [gemmkit](https://crates.io/crates/gemmkit): the core GEMM engine.
- [gemmkit-ndarray](https://crates.io/crates/gemmkit-ndarray): zero-copy adapter over `ndarray` matrix views.
- [gemmkit-nalgebra](https://crates.io/crates/gemmkit-nalgebra): zero-copy adapter over `nalgebra` matrix views.
- [gemmkit-faer](https://crates.io/crates/gemmkit-faer): zero-copy adapter over `faer` matrix views.

## License

Licensed under either of [MIT](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/SomeB1oody/gemmkit/blob/main/LICENSE-APACHE).
