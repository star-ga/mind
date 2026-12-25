// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Strings and maps are records with identity: the values of
//! `fixtures/container_records/values.mind`, on MLIR and in the evaluator.
//! Each function of the fixture stands under its wanted value (`// want N`),
//! so both routes are read against the same numbers.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

#[path = "common/blocker_support.rs"]
mod blocker_support;
mod common;

use blocker_support::{build_project, manifest, output_text};
use common::mindc_bin;
use std::process::Command;

const VALUES: &str = include_str!("fixtures/container_records/values.mind");

/// Name and wanted value of each function that stands under a `// want` line,
/// and under a `// want-mlir` line when `mlir` is set.
fn wanted(mlir: bool) -> Vec<(&'static str, i64)> {
    let lines: Vec<&str> = VALUES.lines().collect();
    let found: Vec<_> = lines
        .windows(2)
        .filter_map(|pair| {
            let only_mlir = || pair[0].strip_prefix("// want-mlir ").filter(|_| mlir);
            let value = pair[0].strip_prefix("// want ").or_else(only_mlir)?;
            let value = value.parse().expect("a number");
            let name = pair[1].strip_prefix("fn ")?.split('(').next()?;
            Some((name, value))
        })
        .collect();
    let mlir_only = VALUES.matches("// want-mlir ").count();
    let marks = VALUES.matches("// want ").count() + if mlir { mlir_only } else { 0 };
    assert!(
        marks > 40 && marks == found.len(),
        "every mark has a function"
    );
    found
}

/// The lines of `out` that are a number, against the wanted values.
fn compare(route: &str, out: &str) {
    let wanted = wanted(route == "MLIR");
    let got: Vec<i64> = out.lines().filter_map(|l| l.trim().parse().ok()).collect();
    assert_eq!(
        got.len(),
        wanted.len(),
        "{route} prints every value:\n{out}"
    );
    let wrong: Vec<_> = wanted
        .iter()
        .zip(&got)
        .filter(|((_, want), got)| want != *got)
        .map(|((name, want), got)| format!("{name}: want {want}, {route} gives {got}"))
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The fixture with a function that prints every value.
fn program(head: &str, mlir: bool) -> String {
    let prints: String = wanted(mlir)
        .iter()
        .map(|(name, _)| format!("    print({name}());\n    print(\"\\n\");\n"))
        .collect();
    format!("{VALUES}\n{head} {{\n{prints}    return 0;\n}}\n")
}

#[test]
fn records_on_mlir() {
    let (build, _dir, artifact) = build_project(&program("fn main() -> i64", true), "values");
    assert!(build.status.success(), "{}", output_text(&build));
    let run = Command::new(&artifact).output().expect("run");
    assert_eq!(run.status.code(), Some(0), "{}", output_text(&run));
    compare("MLIR", &String::from_utf8_lossy(&run.stdout));
}

#[test]
fn records_in_the_evaluator() {
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("values.mind");
    let source = program("fn show() -> i64", false) + "\n#[test]\nfn values() {\n    show();\n}\n";
    std::fs::write(&file, source).expect("write");
    let run = Command::new(mindc_bin())
        .args(["test", "--no-capture", "--threads", "1"])
        .arg(&file)
        .output()
        .expect("run mindc test");
    assert_eq!(run.status.code(), Some(0), "{}", output_text(&run));
    compare("evaluator", &output_text(&run));
}

/// A callee in another module: a literal given to a function that pushes to
/// its parameter is a new record at each call, and a function that only reads
/// gets the shared one.
#[test]
fn a_literal_for_a_function_of_another_module() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("src");
    std::fs::create_dir_all(&src).expect("mkdir");
    std::fs::write(dir.path().join("Mind.toml"), manifest("src/main.mind")).expect("manifest");
    std::fs::write(
        src.join("texts.mind"),
        "import std.string;\n\npub fn grown(s: String) -> i64 {\n    string_push_byte(s, 99);\n    return string_len(s);\n}\n\npub fn size(s: String) -> i64 {\n    return string_len(s);\n}\n",
    )
    .expect("module");
    std::fs::write(
        src.join("main.mind"),
        "import std.string;\nimport texts;\n\nfn main() -> i64 {\n    let mut sum: i64 = 0;\n    let mut i: i64 = 0;\n    while i < 3 {\n        sum = sum * 5 + grown(\"ab\");\n        i = i + 1;\n    }\n    return sum + size(\"ab\");\n}\n",
    )
    .expect("entry");
    let artifact = dir.path().join("two");
    let build = Command::new(mindc_bin())
        .args(["build", "--backend", "mlir", "--no-cache", "--out"])
        .arg(&artifact)
        .current_dir(dir.path())
        .output()
        .expect("run mindc build");
    assert!(build.status.success(), "{}", output_text(&build));
    let run = Command::new(&artifact).output().expect("run");
    // 3, then 3 * 5 + 3, then 18 * 5 + 3; the read-only call adds 2.
    assert_eq!(run.status.code(), Some(95), "{}", output_text(&run));
}

/// `args_push` of std.cli keeps the bytes of the entry: a push onto the string
/// afterwards, also through a second name, does not reach it.
#[test]
fn an_argument_entry_is_a_copy() {
    let source = "import std.string;\nimport std.cli;\n\nfn fill(b: i64) -> String {\n    let s: String = string_new();\n    let mut i: i64 = 0;\n    while i < 16 {\n        string_push_byte(s, b);\n        i = i + 1;\n    }\n    return s;\n}\n\nfn first(second_name: i64) -> i64 {\n    let s: String = fill(97);\n    let t: String = s;\n    let a: Args = args_push(args_new(), s);\n    if second_name == 1 {\n        string_push_byte(t, 98);\n    } else {\n        string_push_byte(s, 98);\n    }\n    let v: String = fill(122);\n    let entry: String = args_get(a, 0);\n    return string_get_byte(entry, 0) + string_len(entry) - string_len(v);\n}\n\nfn main() -> i64 {\n    if first(0) != first(1) {\n        return 1;\n    }\n    return first(0);\n}\n";
    let (build, _dir, artifact) = build_project(source, "entry");
    assert!(build.status.success(), "{}", output_text(&build));
    let run = Command::new(&artifact).output().expect("run");
    assert_eq!(run.status.code(), Some(97), "{}", output_text(&run));
}
