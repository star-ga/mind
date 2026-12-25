// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A refused `mindc build` writes nothing at its output, also with an installed runtime folder.
//! The link wrote a launcher script over the good program before the command refused the module
//! (`--target cerebras`), and a failed link of an accepted module did the same with status 0.
//! A failed CPU build still removes the old file (`public_cpu_native_link.rs`). Mutants: with the
//! link going to `output` in place of the staged file, or with the rename without its
//! `compile_cause` test, the first test is red; without the `holds_program` rule, the last one.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!        --test refused_build_keeps_output`

#![cfg(all(
    unix,
    target_os = "linux",
    target_arch = "x86_64",
    feature = "mlir-build",
    feature = "std-surface"
))]

mod common;

use common::{gate, mindc_bin};
use std::path::Path;
use std::process::{Command, Output};

const GOOD: &str = "fn main() -> i64 {\n    return 42;\n}\n";

fn project() -> tempfile::TempDir {
    let td = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(td.path().join("src")).expect("mkdir");
    std::fs::write(td.path().join("src/main.mind"), GOOD).expect("write");
    let toml = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n";
    std::fs::write(td.path().join("Mind.toml"), toml).expect("write manifest");
    td
}

/// A folder that stands for an installed runtime: an empty library of the wanted name.
fn runtime() -> tempfile::TempDir {
    let td = tempfile::tempdir().expect("tempdir");
    for name in ["wse3", "wse2"] {
        let file = format!("libmind_cerebras_{name}_linux-x64.so");
        std::fs::write(td.path().join(file), b"").expect("write");
    }
    td
}

fn build(root: &Path, lib: Option<&Path>, args: &[&str]) -> Output {
    let mut command = Command::new(mindc_bin());
    command.arg("build").args(args).current_dir(root);
    command.env_remove("MIND_LIB_DIR").env("HOME", root);
    if let Some(lib) = lib {
        command.env("MIND_LIB_DIR", lib);
    }
    command.output().expect("run mindc build")
}

#[test]
fn a_refused_target_leaves_the_program_at_the_output() {
    let lib = runtime();
    for good in ["native", "mlir"] {
        let td = project();
        let flag = format!("--backend={good}");
        let first = build(td.path(), None, &[&flag]);
        if good == "mlir" && !gate::compiled("refused_build_keeps_output", &first) {
            continue;
        }
        let path = td.path().join("target/debug/p");
        let program = std::fs::read(&path).expect("the good program");
        for runtime in [None, Some(lib.path())] {
            for args in [
                &["--backend=mlir", "--target=cerebras"][..],
                &["--backend=native", "--target=cerebras"][..],
                &[
                    "--backend=mlir",
                    "--target=cerebras",
                    "--out=target/debug/p",
                ][..],
            ] {
                let out = build(td.path(), runtime, args);
                let err = String::from_utf8_lossy(&out.stderr);
                assert!(!out.status.success(), "{args:?}: status 0\n{err}");
                let now = std::fs::read(&path).expect("the program is still there");
                assert!(
                    now == program,
                    "{good} {runtime:?} {args:?} changed it:\n{err}"
                );
            }
        }
    }
}

#[test]
fn a_module_that_does_not_compile_writes_nothing_at_the_output() {
    let td = project();
    let first = build(td.path(), None, &["--backend=mlir"]);
    if !gate::compiled("refused_build_keeps_output", &first) {
        return;
    }
    let path = td.path().join("target/debug/p");
    let program = std::fs::read(&path).expect("the good program");
    let lib = runtime();
    std::fs::write(td.path().join("src/main.mind"), "fn main( -> {\n").expect("write");
    for runtime in [None, Some(lib.path())] {
        for backend in ["--backend=mlir", "--backend=native"] {
            let out = build(td.path(), runtime, &[backend]);
            assert!(!out.status.success(), "{backend}: status 0");
            let now = std::fs::read(&path).ok();
            let kept_or_removed = now.is_none_or(|now| now == program);
            assert!(kept_or_removed, "{runtime:?} {backend} wrote over it");
        }
    }
    let left = std::fs::read_dir(td.path().join("target/debug")).expect("list");
    let stray: Vec<_> = left
        .map(|e| e.expect("entry").file_name())
        .filter(|name| name.to_string_lossy().starts_with(".mind-link-"))
        .collect();
    assert!(stray.is_empty(), "the folder of the link stayed: {stray:?}");
}

/// A backend whose installed library does not link: the module compiles, so nothing refuses it
/// but the link. A launcher may stand where no program is, never over one.
#[test]
fn a_failed_link_puts_no_launcher_over_a_program() {
    let td = project();
    let first = build(td.path(), None, &["--backend=mlir"]);
    if !gate::compiled("refused_build_keeps_output", &first) {
        return;
    }
    let path = td.path().join("target/debug/p");
    let program = std::fs::read(&path).expect("the good program");
    let lib = tempfile::tempdir().expect("tempdir");
    let broken = lib.path().join("libmind_cpu_linux-x64.so");
    std::fs::write(broken, b"not a shared object\n").expect("write");
    let toml =
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[targets.cpu]\nbackend = \"host\"\n";
    std::fs::write(td.path().join("Mind.toml"), toml).expect("write manifest");
    let args = ["--backend=mlir", "--no-cache"];
    let out = build(td.path(), Some(lib.path()), &args);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "status 0\n{err}");
    assert!(err.contains("keeps its program"), "{err}");
    assert!(
        std::fs::read(&path).expect("read") == program,
        "changed:\n{err}"
    );
    // Where no program is, the launcher is written as before.
    std::fs::remove_file(&path).expect("remove");
    let out = build(td.path(), Some(lib.path()), &args);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(
        std::fs::read(&path).expect("read").starts_with(b"#!"),
        "{err}"
    );
}
