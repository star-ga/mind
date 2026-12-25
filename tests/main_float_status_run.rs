// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The exit status of a program whose `main` gives an `f64` or an `f32` is 0. The status of a
//! `main` with another result does not move.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test main_float_status_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::PathBuf;
use std::process::{Command, Output};

use common::{gate, require_mindc, scratch_dir};

fn mindc(dir: &PathBuf, args: &[&str]) -> Output {
    Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

/// A folder with these files, and with a manifest when `project` is set.
fn folder(name: &str, project: bool, files: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir("main_status").join(name);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    if project {
        let manifest = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
            [build]\nentry = \"main.mind\"\nbackend = \"mlir\"\n";
        std::fs::write(dir.join("Mind.toml"), manifest).expect("write manifest");
    }
    for (file, source) in files {
        std::fs::write(dir.join(format!("{file}.mind")), source).expect("write source");
    }
    dir
}

/// Status and printed text of the built program, or `None` where the host has no MLIR tools.
fn built(name: &str, project: bool, files: &[(&str, &str)]) -> Option<(i32, String)> {
    let dir = folder(name, project, files);
    let args: &[&str] = if project {
        &["build"]
    } else {
        &["build", "--backend", "mlir", "main.mind"]
    };
    let out = mindc(&dir, args);
    if !gate::compiled(&format!("main_float_status::{name}"), &out) {
        return None;
    }
    let stem = if project { "p" } else { "main" };
    let ran = Command::new(dir.join("target/debug").join(stem))
        .output()
        .expect("run the program");
    let status = ran.status.code().expect("the program ends by itself");
    Some((status, String::from_utf8_lossy(&ran.stdout).into_owned()))
}

#[test]
fn a_float_main_of_one_file_ends_with_status_0() {
    for (name, result, value) in [
        ("f64_zero", "f64", "0.0"),
        ("f64_value", "f64", "2.5"),
        ("f32_zero", "f32", "0.0"),
        ("f32_value", "f32", "2.5"),
    ] {
        let source = format!("fn main() -> {result} {{ print(\"hi\"); return {value}; }}\n");
        if let Some((status, printed)) = built(name, false, &[("main", &source)]) {
            assert_eq!((status, printed.trim()), (0, "hi"), "{source}");
        }
    }
}

/// The call of `main` in another function still gives the float.
#[test]
fn a_float_main_of_a_project_ends_with_status_0() {
    // `lib` is the reserved name of a crate root.
    let util = "pub fn one() -> f64 { return 1.5; }\n";
    let main = "import util;\n\
        fn again(n: i64) -> f64 { if n > 0 { return main() + 1.0; } return 0.5; }\n\
        fn main() -> f64 { let x: f64 = util.one() + again(0); if x == 2.0 { print(\"two\"); } return x; }\n";
    if let Some((status, printed)) = built("f64_project", true, &[("main", main), ("util", util)]) {
        assert_eq!((status, printed.trim()), (0, "two"));
    }
}

#[test]
fn run_ends_with_status_0() {
    for (name, result) in [("run_f64", "f64"), ("run_f32", "f32")] {
        let source = format!("fn main() -> {result} {{ return 2.5; }}\n");
        let dir = folder(name, true, &[("main", &source)]);
        let out = mindc(&dir, &["run"]);
        if gate::compiled(&format!("main_float_status::{name}"), &out) {
            assert_eq!(out.status.code(), Some(0), "{source}");
        }
    }
}

#[test]
fn another_result_keeps_its_status() {
    for (name, source, want) in [
        ("i64", "fn main() -> i64 { return 7; }", 7),
        ("i32", "fn main() -> i32 { return 9; }", 9),
        ("u8", "fn main() -> u8 { return 200; }", 200),
        ("bool", "fn main() -> bool { return true; }", 1),
        ("unit", "fn main() { let a: i64 = 3; }", 0),
    ] {
        if let Some((status, _)) = built(name, false, &[("main", source)]) {
            assert_eq!(status, want, "{source}");
        }
    }
    // The status of a `Result` comes from where its value stands: only that it is not made 0.
    let result = "fn main() -> Result<i64, i64> { return Result::Ok(3); }";
    if let Some((status, _)) = built("result", false, &[("main", result)]) {
        assert_ne!(status, 0, "{result}");
    }
}
