// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A path dependency supplies no `std.` module: `std.<m>` is one module for the whole program.
//! The refusal has programs beside it that build and run.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
use common::gate;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

type Files<'a> = &'a [(&'a str, &'a str)];

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

/// `<base>/app` with a path dependency on `<base>/lib`.
fn packages(base: &Path, backend: &str, app: Files, lib: Files) -> PathBuf {
    for (package, deps) in [
        ("lib", ""),
        ("app", "[dependencies]\nlib = { path = \"../lib\" }\n\n"),
    ] {
        let manifest = format!(
            "[package]\nname = \"{package}\"\nversion = \"0.1.0\"\n\n{deps}[build]\nentry = \"src/main.mind\"\nbackend = \"{backend}\"\n"
        );
        write(base, &format!("{package}/Mind.toml"), &manifest);
    }
    write(base, "lib/src/main.mind", "fn main() -> i64 {\n    0\n}\n");
    for (root, files) in [("app", app), ("lib", lib)] {
        for (name, text) in files {
            write(base, &format!("{root}/src/{name}"), text);
        }
    }
    base.join("app")
}

fn mindc(app: &Path, args: &[&str]) -> Output {
    let home = app.parent().unwrap().join("home");
    fs::create_dir_all(&home).unwrap();
    Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(args)
        .current_dir(app)
        .env("HOME", &home)
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc")
}

fn build(app: &Path) -> Output {
    let lock = mindc(app, &["lock"]);
    assert!(lock.status.success(), "{lock:?}");
    mindc(app, &["build", "--no-cache", "--out", "t"])
}

fn assert_runs(app: &Path, code: i32) {
    let out = build(app);
    if !gate::compiled("path_dependency_names", &out) {
        return;
    }
    let ran = Command::new(app.join("t")).status().unwrap();
    assert_eq!(ran.code(), Some(code), "{out:?}");
}

fn assert_refused(app: &Path, needles: &[&str]) {
    let out = build(app);
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    // The native back end has a status of its own for a refusal.
    let native = err.contains("error[backend-native]");
    assert_eq!(out.status.code(), Some(if native { 3 } else { 1 }), "{err}");
    assert!(!err.contains("panicked"), "{err}");
    assert!(!app.join("t").exists(), "{err}");
    for needle in needles {
        assert!(err.contains(needle), "{needle:?} is absent: {err}");
    }
}

const REGEX: &str = "pub fn rx_kind_match() -> i64 {\n    return 7;\n}\n";

#[test]
fn a_dependency_supplies_no_std_module() {
    let main = "import std.regex;\nimport helper;\n\nfn main() -> i64 {\n    return rx_kind_match() * 0 + zero();\n}\n";
    let app = [("main.mind", main)];
    let zero = "pub fn zero() -> i64 {\n    return 5;\n}\n";
    let import = format!("import crate.std.regex;\n\n{zero}");
    let td = TempDir::new().unwrap();
    let lib = [("std/regex.mind", REGEX), ("helper.mind", &import)];
    assert_refused(
        &packages(td.path(), "mlir", &app, &lib),
        &["lib/src/std/regex.mind", "`lib`", "std."],
    );
    // A `std` folder of the dependency that nothing imports is not part of the build.
    let td = TempDir::new().unwrap();
    let lib = [("std/regex.mind", REGEX), ("helper.mind", zero)];
    assert_runs(&packages(td.path(), "mlir", &app, &lib), 5);
    // The bundled text replaces nothing, and neither does a name that std does not have.
    let td = TempDir::new().unwrap();
    let bundled = include_str!("../std/regex.mind");
    let lib = [("std/regex.mind", bundled), ("helper.mind", &import)];
    assert_runs(&packages(td.path(), "mlir", &app, &lib), 5);
    let td = TempDir::new().unwrap();
    let main = "import helper;\n\nfn main() -> i64 {\n    return zero();\n}\n";
    let helper =
        "import crate.std.tally;\n\npub fn zero() -> i64 {\n    return tally_one() + 4;\n}\n";
    let tally = "pub fn tally_one() -> i64 {\n    return 1;\n}\n";
    let lib = [("std/tally.mind", tally), ("helper.mind", helper)];
    assert_runs(
        &packages(td.path(), "mlir", &[("main.mind", main)], &lib),
        5,
    );
    // With no import of `std.regex`, the dependency reads its own file.
    let td = TempDir::new().unwrap();
    let own = "import crate.std.regex;\n\npub fn zero() -> i64 {\n    return rx_kind_match();\n}\n";
    let lib = [("std/regex.mind", REGEX), ("helper.mind", own)];
    assert_runs(
        &packages(td.path(), "mlir", &[("main.mind", main)], &lib),
        7,
    );
}

/// A bare call means one function in the build and in `mindc test`: a function of the dependency
/// without `pub` keeps its name beside a late one of the runtime, and an end without a value is 0.
#[test]
fn a_call_over_a_dependency_has_one_value_in_the_build_and_in_mindc_test() {
    let freed =
        "fn vec_free(v: i64) -> i64 { return 77; }\npub fn k() -> i64 { return vec_free(1); }\n";
    let free = "let a: Vec = vec_push(vec_new(), 4); return vec_free(a) + 5;";
    let ends = "fn h(n: i64) { if n > 0 { let z: i64 = 6; } }\n\
                pub fn f(n: i64) -> i64 { let (a, b) = (3, h(n)); if n > 3 { return a; } b }\n";
    for (helper, body, want) in [(freed, free, 82), (ends, "return f(1);", 0)] {
        let main = format!(
            "import helper;\nimport std.vec;\nfn score() -> i64 {{ {body} }}\n\
             fn main() -> i64 {{ return score(); }}\n\
             #[test]\nfn right() {{ assert score() == {want}, \"score\"; }}\n\
             #[test]\nfn wrong() {{ assert score() == {want} + 1, \"control\"; }}\n"
        );
        let td = TempDir::new().unwrap();
        let (app, lib) = ([("main.mind", &*main)], [("helper.mind", helper)]);
        let app = packages(td.path(), "mlir", &app, &lib);
        assert_runs(&app, want);
        let out = mindc(&app, &["test", "src/main.mind"]);
        let said = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(said.contains("1 passed; 1 failed"), "{out:?}");
        assert!(said.contains("---- main::wrong ----"), "{out:?}");
    }
}
