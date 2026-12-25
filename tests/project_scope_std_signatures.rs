// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A call of a std function keeps its declared signature where the project
//! scope is installed (a library build, a flat file with a sibling import), so
//! the library gives what the executable gives.
//!
//! Gate: `cargo test --release --test project_scope_std_signatures`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, mindc_bin, scratch_dir};

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TARGET: &str = "project_scope_std_signatures";
const TOML: &str =
    "[package]\nname = \"p\"\nversion = \"0.0.1\"\n\n[build]\nentry = \"main.mind\"\n";

fn project(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir(TARGET).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create project");
    fs::write(dir.join("Mind.toml"), TOML).expect("write Mind.toml");
    for (file, text) in files {
        fs::write(dir.join(file), text).expect("write source");
    }
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    let out = Command::new(mindc_bin())
        .args(args)
        .current_dir(dir)
        .output();
    out.expect("spawn mindc")
}

fn probe(dir: &Path) -> String {
    let code =
        "import ctypes,sys\nf=ctypes.CDLL(sys.argv[1]).probe\nf.restype=ctypes.c_int64\nprint(f())";
    let so = dir.join("p.so");
    let out = Command::new("python3")
        .args(["-I", "-c", code])
        .arg(so)
        .output();
    let out = out.expect("python3 on PATH");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// The value of `probe` from the library of the project, or `None` without a backend.
fn library(name: &str, files: &[(&str, &str)]) -> Option<String> {
    let dir = project(name, files);
    let args = [
        "build",
        "--backend",
        "mlir",
        "--emit",
        "cdylib",
        "--no-cache",
        "--out",
        "p.so",
    ];
    let value = gate::compiled(TARGET, &mindc(&dir, &args)).then(|| probe(&dir));
    let _ = fs::remove_dir_all(&dir);
    value
}

fn gives_42(name: &str, files: &[(&str, &str)]) {
    if let Some(value) = library(name, files) {
        assert_eq!(value, "42", "{name}");
    }
}

fn main_of(head: &str, body: &str) -> String {
    format!("{head}\npub fn probe() -> i64 {{\n{body}\n}}\n")
}

const DETMATH: &str = "import std.detmath;\n";

#[test]
fn a_nan_from_std_is_unequal_to_itself_in_a_library() {
    let bound = "    let q: f64 = canonical_qnan();\n    if q != q { return 42; }\n    return 7;";
    gives_42("nan_bound", &[("main.mind", &main_of(DETMATH, bound))]);
    let direct = "    if canonical_qnan() == canonical_qnan() { return 7; }\n    return 42;";
    gives_42("nan_direct", &[("main.mind", &main_of(DETMATH, direct))]);
}

#[test]
fn f64_and_f32_arguments_reach_std_in_a_library() {
    let plain = "    if exp(0.0) == 1.0 && det_sqrt(9.0) == 3.0 { return 42; }\n    return 7;";
    gives_42("f64", &[("main.mind", &main_of(DETMATH, plain))]);
    let widen = "    let x: f32 = 4.0;\n    if det_sqrt(x) == 2.0 { return 42; }\n    return 7;";
    gives_42("f32", &[("main.mind", &main_of(DETMATH, widen))]);
    let dropped = "    exp(0.0);\n    return 42;";
    gives_42("dropped", &[("main.mind", &main_of(DETMATH, dropped))]);
    let block = "module inner {\n    import std.detmath;\n\n    pub fn half() -> f64 {\n        return exp(0.0) / 2.0;\n    }\n}\n";
    let half = "    if half() == 0.5 { return 42; }\n    return 7;";
    gives_42("block", &[("main.mind", &main_of(block, half))]);
    let alias = "    if dm.cos(0.0) == 1.0 { return 42; }\n    return 7;";
    gives_42(
        "alias",
        &[("main.mind", &main_of("use std.detmath as dm;\n", alias))],
    );
}

#[test]
fn std_through_a_sibling_with_mixed_arguments() {
    let other = "import std.detmath;\n\npub fn h(n: i64, x: f64) -> f64 {\n    if n == 3 { return det_sqrt(x) + det_sqrt(x); }\n    return 0.0;\n}\n";
    let body = "    if h(3, 9.0) == 6.0 { return 42; }\n    return 7;";
    gives_42(
        "sibling",
        &[
            ("main.mind", &main_of("use other;\n", body)),
            ("other.mind", other),
        ],
    );
}

#[test]
fn a_flat_shared_library_with_a_sibling_import() {
    let body =
        "    let q: f64 = canonical_qnan();\n    if q != q { return 42; }\n    return one();";
    let main = main_of("use other;\nimport std.detmath;\n", body);
    let dir = project(
        "flat",
        &[
            ("main.mind", &main),
            ("other.mind", "pub fn one() -> i64 {\n    return 7;\n}\n"),
        ],
    );
    if gate::compiled(
        TARGET,
        &mindc(&dir, &["main.mind", "--emit-shared", "p.so"]),
    ) {
        assert_eq!(probe(&dir), "42");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_wrong_number_of_arguments_is_refused_under_the_scope() {
    let body = "    let mut s: String = string_new();\n    s = string_push_byte(s, 42, 1);\n    return string_get_byte(s, 0);";
    let dir = project(
        "arity",
        &[("main.mind", &main_of("import std.string;\n", body))],
    );
    let out = mindc(
        &dir,
        &[
            "build",
            "--backend",
            "mlir",
            "--emit",
            "cdylib",
            "--no-cache",
            "--out",
            "p.so",
        ],
    );
    let text =
        String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success() && !dir.join("p.so").exists(),
        "{text}"
    );
    assert!(text.contains("argument(s); got"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_sibling_keeps_its_name() {
    // Builds today: a std export of the same name must not take the signature away.
    let other = "pub fn io_isatty(x: f64) -> f64 {\n    return x + x;\n}\n";
    let body = "    if io_isatty(2.0) == 4.0 { return 42; }\n    return 7;";
    gives_42(
        "own_name",
        &[
            ("main.mind", &main_of("use other;\n", body)),
            ("other.mind", other),
        ],
    );
}

#[test]
fn a_sibling_wins_over_an_imported_std_name() {
    let other = "pub fn exp(n: i64) -> i64 {\n    return n + 40;\n}\n";
    let main = main_of("use other;\nimport std.detmath;\n", "    return exp(2);");
    gives_42("two_owners", &[("main.mind", &main), ("other.mind", other)]);
    let item = main_of(
        "import other.exp;\nimport std.detmath;\n",
        "    return exp(2);",
    );
    gives_42(
        "two_owners_item",
        &[("main.mind", &item), ("other.mind", other)],
    );
}

#[test]
fn a_sibling_wins_where_the_std_types_fit_the_call() {
    // A float function of the same types: the std one would give another value.
    let other = "pub fn exp(x: f64) -> f64 {\n    return x + 42.0;\n}\n";
    let body = "    if exp(0.0) == 42.0 { return 42; }\n    return 7;";
    let main = main_of("use other;\nimport std.detmath;\n", body);
    gives_42("same_types", &[("main.mind", &main), ("other.mind", other)]);
    // A vector is an `i64` value: the sibling takes it, as the checker does.
    let other = "pub fn vec_len(v: i64) -> i64 {\n    return 99;\n}\n";
    let body = "    let mut v: Vec<i64> = vec_new();\n    v = vec_push(v, 5);\n    if vec_len(v) == 99 { return 42; }\n    return 7;";
    let main = main_of("use other;\nimport std.vec;\n", body);
    gives_42("vector", &[("main.mind", &main), ("other.mind", other)]);
}

#[test]
fn a_std_name_without_its_import_stays_unknown() {
    // The sibling imports the module, the file that calls does not.
    let other = "import std.detmath;\n\npub fn root(x: f64) -> f64 {\n    return det_sqrt(x);\n}\n";
    let body = "    if det_sqrt(root(81.0)) == 3.0 { return 42; }\n    return 7;";
    let files = [
        ("main.mind", main_of("use other;\n", body)),
        ("other.mind", other.to_string()),
    ];
    let files: Vec<(&str, &str)> = files.iter().map(|(f, t)| (*f, t.as_str())).collect();
    let dir = project("no_import", &files);
    let out = mindc(&dir, &["check", "--no-fmt", "--no-lint", "main.mind"]);
    let text =
        String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout);
    assert!(!out.status.success() && text.contains("E2003"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_name_that_a_sibling_defines_is_not_called_with_the_types_of_std() {
    // The linker gives both calls the function of the sibling, so the call of
    // `main` must not be built with the types of the std function.
    let list = "export { one }\n\nfn cos(n: i64) -> i64 {\n    return n + 40;\n}\n\npub fn one() -> i64 {\n    return cos(1);\n}\n";
    let body = "    if cos(0.0) == 1.0 && one() == 41 { return 42; }\n    return 7;";
    let main = main_of("use other;\nimport std.detmath;\n", body);
    for (name, other) in [("unexported", list), ("exported", &list[16..])] {
        let dir = project(name, &[("main.mind", &main), ("other.mind", other)]);
        let args = [
            "build",
            "--backend",
            "mlir",
            "--emit",
            "cdylib",
            "--no-cache",
            "--out",
            "p.so",
        ];
        let out = mindc(&dir, &args);
        // Refused, or the value of the text; never a third value.
        if out.status.success() {
            assert_eq!(probe(&dir), "42", "{name}");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
