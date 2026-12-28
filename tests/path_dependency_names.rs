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
    // A std module that the compiler makes has no text to compare: each file with its name is refused.
    let abs = "pub fn abs(x: i64) -> i64 {\n    return x * 0 + 77;\n}\n";
    let import_math = format!("import crate.std.math;\n\n{zero}");
    let lib = [("std/math.mind", abs), ("helper.mind", &import_math)];
    for call in ["std.math.abs(0 - 5)", "math.abs(0 - 5)", "abs(0 - 5)"] {
        let main = format!(
            "import std.math;\nimport helper;\n\nfn main() -> i64 {{\n    return {call};\n}}\n"
        );
        let app = [("main.mind", main.as_str())];
        let td = TempDir::new().unwrap();
        let needles = ["`std.math`", "lib/src/std/math.mind", "`lib`"];
        assert_refused(&packages(td.path(), "mlir", &app, &lib), &needles);
        // The same program with a file that nothing imports.
        let td = TempDir::new().unwrap();
        let unused = [("std/math.mind", abs), ("helper.mind", zero)];
        assert_runs(&packages(td.path(), "mlir", &app, &unused), 5);
    }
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

/// `std.math` and its like have no source. A call that is written with the module is the function
/// of std, whatever file of the program has a function of that name; the bare name is the
/// program's.
#[test]
fn a_call_with_the_word_of_std_math_is_the_function_of_std() {
    let abs = "pub fn abs(x: i64) -> i64 {\n    return x * 0 + 77;\n}\n";
    let zero = "pub fn zero() -> i64 {\n    return 5;\n}\n";
    let program = |head: &str, call: &str| {
        format!("import std.math;\n{head}\nfn main() -> i64 {{\n    return {call};\n}}\n")
    };
    let runs = |app: Files, lib: Files, code: i32| {
        let td = TempDir::new().unwrap();
        assert_runs(&packages(td.path(), "mlir", app, lib), code);
    };
    let written = ["std.math.abs(0 - 5)", "math.abs(0 - 5)"];
    for (file, import) in [
        ("other.mind", "import crate.other;\n\n"),
        ("math.mind", "import crate.math;\n\n"),
        ("vendor/std/math.mind", "import crate.vendor.std.math;\n\n"),
        ("helper.mind", ""),
    ] {
        let helper = match import {
            "" => format!("{abs}\n{zero}"),
            _ => format!("{import}{zero}"),
        };
        let lib = [(file, abs), ("helper.mind", helper.as_str())];
        for (call, code) in written
            .iter()
            .map(|call| (*call, 5))
            .chain([("abs(0 - 5)", 77)])
        {
            let main = program("import helper;\n", call);
            runs(&[("main.mind", &main)], &lib, code);
        }
    }
    // One file, with other functions, other names of the module and other places of the call.
    let own = abs.replace("pub ", "");
    let max = "fn max(a: i64, b: i64) -> i64 {\n    return a * 0 + b * 0 + 77;\n}\n";
    let float = "fn abs(x: f64) -> f64 {\n    return x * 0.0 + 77.0;\n}\n";
    let constant = format!("{own}\nconst K: i64 = math.abs(0 - 5);\n");
    let absx = own.replace("abs", "absx");
    for (head, call, code) in [
        (own.as_str(), "std.math.abs(0 - 5)", 5),
        (&own, "math.abs(math.abs(0 - 5) - 10) + abs(1)", 82),
        (&own, "std::math::abs(0 - 5)", 5),
        (&constant, "K", 5),
        (float, "std.math.abs(0.0 - 5.0) as i64", 5),
        (float, "std.math.abs(0 - 5)", 5),
        (max, "std.math.max(3, 5)", 5),
        (max, "std.math.min(3, 5) + std.math.pow(2, 3)", 11),
        (&absx, "std.math.abs(0 - 5) + absx(1)", 82),
        // The name of an import of std is not one of the program.
        ("import std.detmath;\n", "math.pow(2.0, 3.0) as i64", 8),
    ] {
        runs(&[("main.mind", &program(head, call))], &[], code);
    }
    // The other functions of such a module have no name of their own: one of the program is refused.
    let mean = "fn mean(x: i64) -> i64 {\n    return x * 0 + 77;\n}\n";
    let refused = [
        ("std.math.mean(1)", "`std.math.mean`"),
        ("std.math.abs(1, 2)", "expects 1"),
    ];
    for (call, needle) in refused {
        let td = TempDir::new().unwrap();
        let main = program(mean, call);
        assert_refused(
            &packages(td.path(), "mlir", &[("main.mind", &main)], &[]),
            &[needle],
        );
    }
    runs(&[("main.mind", &program(mean, "mean(1)"))], &[], 77);
    // A module `math` of the program keeps its word, and a file of the root replaces the module.
    let main = program("import math;\n", "math.abs(0 - 5)");
    runs(&[("main.mind", &main), ("math.mind", abs)], &[], 77);
    let main = program("import geo.math;\n", "math.abs(0 - 5)");
    let td = TempDir::new().unwrap();
    let app = [("main.mind", main.as_str()), ("geo/math.mind", abs)];
    assert_refused(
        &packages(td.path(), "mlir", &app, &[]),
        &["`math` names two modules"],
    );
    let main = program(
        "import geo.math;\n",
        "std.math.abs(0 - 5) + geo.math.abs(1)",
    );
    runs(&[("main.mind", &main), ("geo/math.mind", abs)], &[], 82);
    let main = program("", "std.math.abs(0 - 5)");
    runs(&[("main.mind", &main), ("std/math.mind", abs)], &[], 77);
}
