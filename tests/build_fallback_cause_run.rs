// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A refused build says why. A module that does not parse, or that lowering does not cover, is
//! named with its file, line and code BEFORE the `E5005` line of the refusal, which keeps its
//! code, its text and its exit status. A project that builds prints no diagnostic.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::gate;

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::TempDir;

const E5005: &str = "error[build][E5005]: public CPU executable requires every source module to \
                     compile natively; refusing to link a runtime-JIT fallback object";
const MAIN: &str = "import util\n\nfn main() -> i64 {\n    util.f()\n}\n";
const UTIL: &str = "pub fn f() -> i64 {\n    0\n}\n";
// The `}` of line 3 stands where an expression is wanted.
const BROKEN_UTIL: &str = "pub fn f() -> i64 {\n    let x = (\n}\n";
const BROKEN_MAIN: &str = "fn main() -> i64 {\n    let x = (\n}\n";
const NOT_LOWERED: &str = "fn main() -> i64 {\n    let x = 5\n    x.nope()\n}\n";

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
    fs::write(path, text).expect("write");
}

fn package(root: &Path, dir: &str, name: &str, deps: &str, files: &[(&str, &str)]) {
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n{deps}[build]\nentry = \"src/main.mind\"\n"
    );
    write(root, &format!("{dir}/Mind.toml"), &manifest);
    for (file, text) in files {
        write(root, &format!("{dir}/src/{file}"), text);
    }
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

fn build(dir: &Path, emit: &str) -> (Option<i32>, String) {
    let emit = format!("--emit={emit}");
    let args = [
        "build",
        "--backend",
        "mlir",
        &emit,
        "--no-cache",
        "--out=p.bin",
    ];
    let out = mindc(dir, &args);
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The binary build of `dir` is refused with `E5005`, and every needle stands before that line.
fn assert_cause_then_refusal(dir: &Path, needles: &[&str]) {
    let (code, err) = build(dir, "binary");
    assert_eq!(code, Some(1), "{err}");
    let refusal = err
        .find(E5005)
        .unwrap_or_else(|| panic!("no E5005:\n{err}"));
    for needle in needles {
        assert!(err[..refusal].contains(needle), "`{needle}` first:\n{err}");
    }
}

#[test]
fn a_parse_error_of_the_entry_names_its_line() {
    let td = TempDir::new().expect("tempdir");
    package(td.path(), "p", "p", "", &[("main.mind", BROKEN_MAIN)]);
    let dir = td.path().join("p");
    assert_cause_then_refusal(&dir, &["error[parse][E1001]", "src/main.mind:3:1"]);
    let (code, err) = build(&dir, "cdylib");
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("src/main.mind does not parse (line 3, column 1: error[parse][E1001]"));
}

#[test]
fn a_parse_error_of_an_imported_module_names_the_module_and_its_line() {
    let td = TempDir::new().expect("tempdir");
    let files = [("main.mind", MAIN), ("util.mind", BROKEN_UTIL)];
    package(td.path(), "p", "p", "", &files);
    let dir = td.path().join("p");
    assert_cause_then_refusal(&dir, &["error[parse][E1001]", "src/util.mind:3:1"]);
    let (code, err) = build(&dir, "cdylib");
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("src/util.mind does not parse (line 3, column 1: error[parse][E1001]"));
}

#[test]
fn a_parse_error_of_a_dependency_names_its_file_and_line() {
    let td = TempDir::new().expect("tempdir");
    let lib = [
        ("main.mind", "fn main() -> i64 {\n    0\n}\n"),
        ("helper.mind", BROKEN_UTIL),
    ];
    package(td.path(), "lib", "helper", "", &lib);
    let deps = "[dependencies]\nhelper = { path = \"../lib\" }\n\n";
    let main = "import helper\n\nfn main() -> i64 {\n    helper.f()\n}\n";
    package(td.path(), "app", "app", deps, &[("main.mind", main)]);
    let app = td.path().join("app");
    let lock = mindc(&app, &["lock"]);
    assert!(lock.status.success(), "mindc lock");
    assert_cause_then_refusal(&app, &["error[parse][E1001]", "lib/src/helper.mind:3:1"]);
}

#[test]
fn a_lowering_that_is_not_covered_names_its_line() {
    let td = TempDir::new().expect("tempdir");
    package(td.path(), "p", "p", "", &[("main.mind", NOT_LOWERED)]);
    let dir = td.path().join("p");
    assert_cause_then_refusal(&dir, &["[E6009]", "src/main.mind:3:5"]);
    let (code, err) = build(&dir, "cdylib");
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("src/main.mind:3:5"), "{err}");
}

#[test]
fn a_project_that_builds_prints_no_diagnostic() {
    let td = TempDir::new().expect("tempdir");
    let files = [("main.mind", MAIN), ("util.mind", UTIL)];
    package(td.path(), "p", "p", "", &files);
    let dir = td.path().join("p");
    let args = ["build", "--backend", "mlir", "--no-cache", "--out=p.bin"];
    let out = mindc(&dir, &args);
    if !gate::compiled("build_fallback_cause_run", &out) {
        return;
    }
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!err.contains("error[") && !err.contains("[WARN]"), "{err}");
}
