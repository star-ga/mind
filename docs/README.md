# MIND Documentation

This directory collects deep technical documentation for the MIND language, compiler, and runtime. Each guide is designed to be published later at `mindlang.dev/docs/*` without changing the internal paths.

## Core Guides

- [CLI Reference](cli.md)
- [Tools of `mindc` that are written in MIND](mind-tools.md)
- [Architecture](architecture.md)
- [Type System](type-system.md)
- [Semantic profile: what a test shows for each construct and target](semantic-profile.md)
- [Autodiff](autodiff.md)
- [IR & MLIR Integration](ir-mlir.md)
- [FFI & Runtime Embedding](ffi-runtime.md)
- [std.procgroup: run many child processes](std-procgroup.md)
- [UTF-8, the text of an f64, files by a String, the regex subset, and the byte ring](std-text.md)
- [Benchmarks](benchmarks.md)
- [Roadmap](roadmap.md)
- [Bounded formal-mathematics examples](../examples/formal_verification/README.md)

For historical design notes see [`design/`](design/) and [`rfcs/`](rfcs/). Reference material for the surface language lives in [`specs/`](specs/).
