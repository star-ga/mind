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
    if let Some(ran) = answer(app) {
        assert_eq!(ran, Some(code), "{app:?}");
    }
}

/// The status of the built program; `None` where this host builds none.
fn answer(app: &Path) -> Option<Option<i32>> {
    let out = build(app);
    gate::compiled("path_dependency_names", &out)
        .then(|| Command::new(app.join("t")).status().unwrap().code())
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

/// The value of a constant is worked out where it is read. A call in it that is written with the
/// word of `std.math` is the function of std for each reader, in its own file and in another one.
// Mutant: the tables of the constants take the values as the parser gives them.
#[test]
fn a_constant_that_calls_std_math_has_one_value_for_each_reader() {
    let abs = "fn abs(x: i64) -> i64 {\n    return x * 0 + 77;\n}\n";
    let max = "fn max(a: i64, b: i64) -> i64 {\n    return a * 0 + b * 0 + 77;\n}\n";
    let float = "fn abs(x: f64) -> f64 {\n    return x * 0.0 + 77.0;\n}\n";
    let shown = format!("pub {abs}");
    let shown_max = format!("pub {max}");
    let absx = abs.replace("abs", "absx");
    let k = "pub const K: i64 = math.abs(0 - 5);\n";
    let std_k = "pub const K: i64 = std.math.abs(0 - 5);\n";
    let max_k = "pub const K: i64 = math.max(3, 5);\n";
    let float_k = "pub const K: f64 = math.abs(0.0 - 5.0);\n";
    let chain = "const J: i64 = math.abs(0 - 5);\npub const K: i64 = J;\n";
    let both = format!("{k}pub fn here() -> i64 {{\n    return K;\n}}\n");
    let file = |head: &str, constant: &str| format!("import std.math;\n{head}{constant}");
    let reads = |import: &str, own: &str, value: &str| {
        format!("import {import};\n{own}\nfn main() -> i64 {{\n    return {value};\n}}\n")
    };
    let mut wrong = Vec::new();
    let mut runs = |row: String, app: Files, lib: Files, code: i32| {
        let td = TempDir::new().unwrap();
        let ran = answer(&packages(td.path(), "mlir", app, lib));
        if ran.is_some_and(|ran| ran != Some(code)) {
            wrong.push(format!("{ran:?} for {code}: {row}"));
        }
    };
    for (head, constant, value, code) in [
        (abs, k, "other.K", 5),
        (&shown, k, "other.K", 5),
        (abs, std_k, "other.K", 5),
        (&shown, std_k, "other.K", 5),
        (max, max_k, "other.K", 5),
        (&shown_max, max_k, "other.K", 5),
        (float, float_k, "other.K as i64", 5),
        (abs, chain, "other.K", 5),
        ("import third;\n", k, "other.K", 5),
        // The bare name, and the reader in both files.
        (abs, k, "K", 5),
        (abs, &both, "other.here() + other.K", 10),
        // The reader has such a function too.
        (abs, k, "other.K + abs(1)", 82),
        // No function of that name, another name, and the function of the program by its bare name.
        ("", k, "other.K", 5),
        (&absx, k, "other.K", 5),
        (abs, "pub const K: i64 = abs(0 - 5);\n", "other.K", 77),
    ] {
        let own = if value.contains("abs(1)") { abs } else { "" };
        let main = reads("other", own, value);
        let other = file(head, constant);
        let app = [
            ("main.mind", main.as_str()),
            ("other.mind", other.as_str()),
            ("third.mind", shown.as_str()),
        ];
        // A control stands without a function `abs` in another file.
        let files = if head.contains("third") { 3 } else { 2 };
        runs(format!("{value} of\n{other}"), &app[..files], &[], code);
    }
    // The constant of a dependency, with the function beside it and in another file of it.
    let main = reads("helper", "", "helper.K");
    for (head, constant) in [(abs, k), ("import more;\n", std_k)] {
        let helper = file(head, constant);
        let lib = [("helper.mind", helper.as_str()), ("more.mind", &shown)];
        let row = format!("a dependency with\n{helper}");
        runs(row, &[("main.mind", &main)], &lib, 5);
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A shared library sees only the functions of the modules that its file imports. A constant of
/// another file has the value there that it has in its own file, or the read is refused.
// Mutants: the captured imports are not given to `all_named`; `of_std::unseen` answers no.
#[test]
fn a_constant_of_another_file_has_its_own_value_in_a_shared_library() {
    let abs = "pub fn abs(x: i64) -> i64 {\n    return x * 0 + 77;\n}\n";
    let main = "import other;\n\npub fn given() -> i64 {\n    return other.K;\n}\n\nfn main() -> i64 {\n    return given();\n}\n";
    let k = "pub const K: i64 = math.abs(0 - 5);\n";
    let of_std = format!("import std.math;\n{abs}{k}");
    let of_program = format!("import math;\n{k}");
    // The file `geo/math.mind` alone has the name `math`, so the word is the module of the program.
    let beside_std = format!("import std.math;\nimport math;\n{k}");
    // A file that imports the module of the function too sees it.
    let seen = format!("import math;\n{main}");
    for (main, other, value) in [
        (main, &of_std, Some(5)),
        (main, &of_program, None),
        (main, &beside_std, None),
        (&seen, &of_program, Some(77)),
        (&seen, &beside_std, Some(77)),
    ] {
        let td = TempDir::new().unwrap();
        let app = [
            ("main.mind", main),
            ("other.mind", other.as_str()),
            ("geo/math.mind", abs),
        ];
        let app = packages(td.path(), "mlir", &app, &[]);
        assert!(mindc(&app, &["lock"]).status.success());
        let out = mindc(&app, &["src/main.mind", "--emit-shared", "x.so"]);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        let Some(value) = value else {
            assert!(!out.status.success(), "{other}");
            let why = "calls `abs` of `crate.geo.math`, which this module does not see";
            assert!(err.contains(why), "{other}{err}");
            continue;
        };
        if !gate::compiled("path_dependency_names", &out) {
            continue;
        }
        let given = unsafe {
            let library = libloading::Library::new(app.join("x.so")).unwrap();
            let given: libloading::Symbol<unsafe extern "C" fn() -> i64> =
                library.get(b"given").unwrap();
            given()
        };
        assert_eq!(given, value, "{other}");
    }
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
