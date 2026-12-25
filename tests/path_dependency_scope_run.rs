// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a path dependency may take from a build, and what a project `std/<m>.mind` replaces.
//!
//! A build has one name space. An import of a dependency that means its own package, or a
//! package that only it declares, must not bind a module of another package: the program is
//! refused by name. Each refusal has the near program that keeps its value.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
use common::{gate, mindc_bin};

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::TempDir;

/// `(path below the test folder, text)`; a `Mind.toml` text gets its `[package]` head here.
type Files<'a> = &'a [(&'a str, &'a str)];

const BUILD: &str = "[build]\nentry = \"src/main.mind\"\n";
const ON_LIB: &str = "[dependencies]\nhelper = { path = \"../lib\" }\n";
const LIB_MAIN: &str = "fn main() -> i64 {\n    return 0;\n}\n";
const CAP_10: &str = "pub fn cap() -> i64 {\n    return 10;\n}\n";
const CAP_1000: &str = "pub fn cap() -> i64 {\n    return 1000;\n}\n";
const CLAMP: &str = "pub fn clamp(x: i64) -> i64 {\n    if x > cap() {\n        \
                     return cap();\n    }\n    return x;\n}\n";
const APP_CLAMP: &str = "import helper;\npub fn main() -> i64 {\n    return clamp(50);\n}\n";

fn write(base: &Path, files: Files) {
    for (rel, text) in files {
        let path = base.join(rel);
        fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        let head = if rel.ends_with("Mind.toml") {
            "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n"
        } else {
            ""
        };
        fs::write(path, format!("{head}{text}")).expect("write");
    }
}

fn mindc(base: &Path, args: &[&str]) -> Output {
    Command::new(mindc_bin())
        .args(args)
        .current_dir(base.join("app"))
        .env("HOME", base.join("home"))
        .env("XDG_CACHE_HOME", base.join("home/.cache"))
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc")
}

fn build(base: &Path, files: Files) -> Output {
    write(base, files);
    fs::create_dir_all(base.join("home")).expect("home");
    mindc(base, &["lock"]);
    mindc(
        base,
        &["build", "--backend", "mlir", "--no-cache", "--out", "t"],
    )
}

fn log(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

#[track_caller]
fn gives(files: Files, expected: i32) {
    gives_and_says(files, expected, &[]);
}

/// The program ends with `expected`, and the build says each needle.
#[track_caller]
fn gives_and_says(files: Files, expected: i32, needles: &[&str]) {
    let td = TempDir::new().expect("tempdir");
    let out = build(td.path(), files);
    if !gate::compiled("path_dependency_scope_run", &out) {
        return;
    }
    let text = log(&out);
    assert!(out.status.success(), "{text}");
    let ran = Command::new(td.path().join("app/t")).status().expect("run");
    assert_eq!(ran.code(), Some(expected), "{text}");
    for needle in needles {
        assert!(text.contains(needle), "{needle:?} is absent\n{text}");
    }
}

/// Status 1, every needle, no panic, no image.
#[track_caller]
fn refused(files: Files, needles: &[&str]) {
    let td = TempDir::new().expect("tempdir");
    let out = build(td.path(), files);
    let text = log(&out);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(!text.contains("panicked"), "{text}");
    assert!(!td.path().join("app/t").exists(), "{text}");
    for needle in needles {
        assert!(text.contains(needle), "{needle:?} is absent\n{text}");
    }
}

#[test]
fn a_module_of_an_undeclared_nested_dependency_is_not_taken_from_the_project() {
    let app = format!("{ON_LIB}{BUILD}");
    let lib = format!("[dependencies]\nlimits = {{ path = \"../limits\" }}\n{BUILD}");
    let helper = format!("import limits;\n{CLAMP}");
    let mut files = vec![
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", APP_CLAMP),
        ("app/src/limits.mind", CAP_1000),
        ("lib/Mind.toml", lib.as_str()),
        ("lib/src/main.mind", LIB_MAIN),
        ("lib/src/helper.mind", helper.as_str()),
        ("limits/Mind.toml", BUILD),
        ("limits/src/main.mind", LIB_MAIN),
        ("limits/src/limits.mind", CAP_10),
    ];
    refused(&files, &["`limits`", "declare `limits`"]);
    // Declared by the project, and no second module of that name: the value of `limits`.
    let declared = format!(
        "[dependencies]\nhelper = {{ path = \"../lib\" }}\nlimits = {{ path = \"../limits\" }}\n\
         {BUILD}"
    );
    files[0].1 = declared.as_str();
    files.remove(2);
    gives(&files, 10);
}

#[test]
fn an_import_of_a_dependency_is_resolved_in_its_own_package_first() {
    let app = format!("{ON_LIB}{BUILD}");
    let helper = format!("import util;\n{CLAMP}");
    let mut files = vec![
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", APP_CLAMP),
        ("lib/Mind.toml", BUILD),
        ("lib/src/main.mind", LIB_MAIN),
        ("lib/src/helper.mind", helper.as_str()),
        ("lib/src/deep/util.mind", CAP_10),
    ];
    gives(&files, 10);
    files.push(("app/src/util.mind", CAP_1000));
    refused(&files, &["imports `util`", "rename one of the two modules"]);
}

#[test]
fn the_crate_of_a_dependency_is_not_the_crate_of_the_project() {
    let app = format!("{ON_LIB}{BUILD}");
    let main = "import helper;\npub fn base() -> i64 {\n    return 1000;\n}\n\
                pub fn main() -> i64 {\n    return add_base(1);\n}\n";
    let root = "pub fn base() -> i64 {\n    return 10;\n}\nfn main() -> i64 {\n    return 0;\n}\n";
    for helper in [
        "import crate;\npub fn add_base(x: i64) -> i64 {\n    return x + base();\n}\n",
        "import main;\npub fn add_base(x: i64) -> i64 {\n    return x + main.base();\n}\n",
        "import main as m;\npub fn add_base(x: i64) -> i64 {\n    return x + m.base();\n}\n",
    ] {
        let files = [
            ("app/Mind.toml", app.as_str()),
            ("app/src/main.mind", main),
            ("lib/Mind.toml", BUILD),
            ("lib/src/main.mind", root),
            ("lib/src/helper.mind", helper),
        ];
        refused(&files, &["`base`", "crate root"]);
    }
}

#[test]
fn an_import_of_main_that_a_dependency_does_not_use_is_left_as_it_is() {
    let app = format!("{ON_LIB}{BUILD}");
    let root = "pub fn cap() -> i64 {\n    return 1;\n}\nfn main() -> i64 {\n    return 0;\n}\n";
    let files = [
        ("app/Mind.toml", app.as_str()),
        (
            "app/src/main.mind",
            "import helper;\npub fn main() -> i64 {\n    return run();\n}\n",
        ),
        ("lib/Mind.toml", BUILD),
        ("lib/src/main.mind", root),
        ("lib/src/util.mind", CAP_10),
        (
            "lib/src/helper.mind",
            "import main;\nimport crate.util;\npub fn run() -> i64 {\n    return util.cap();\n}\n",
        ),
    ];
    gives(&files, 10);
}

#[test]
fn a_name_of_the_crate_root_that_is_only_written_is_no_use_of_it() {
    let app = format!("{ON_LIB}{BUILD}");
    let root = "pub fn base() -> i64 {\n    return 10;\n}\nfn main() -> i64 {\n    return 0;\n}\n";
    let helper = "import crate;\n// base\nstruct P {\n    base: i64,\n}\n\
                  fn twice(base: i64) -> i64 {\n    return base + base;\n}\n\
                  pub fn add_base(x: i64) -> i64 {\n    let p: P = P { base: x };\n    \
                  let base: i64 = p.base;\n    return twice(base);\n}\n";
    let files = [
        ("app/Mind.toml", app.as_str()),
        (
            "app/src/main.mind",
            "import helper;\npub fn main() -> i64 {\n    return add_base(21);\n}\n",
        ),
        ("lib/Mind.toml", BUILD),
        ("lib/src/main.mind", root),
        ("lib/src/helper.mind", helper),
    ];
    gives(&files, 42);
}

#[test]
fn an_import_of_a_nested_dependency_that_gives_no_name_takes_nothing() {
    let app = format!("{ON_LIB}{BUILD}");
    let lib = format!("[dependencies]\nlimits = {{ path = \"../limits\" }}\n{BUILD}");
    let helper = format!("import limits;\n{CAP_10}{CLAMP}");
    let user = format!("import limits;\n{CLAMP}");
    let mut files = vec![
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", APP_CLAMP),
        ("lib/Mind.toml", lib.as_str()),
        ("lib/src/main.mind", LIB_MAIN),
        ("lib/src/helper.mind", helper.as_str()),
        ("limits/Mind.toml", BUILD),
        ("limits/src/main.mind", LIB_MAIN),
        ("limits/src/limits.mind", CAP_10),
    ];
    gives(&files, 10);
    // A name that only the nested module declares would not be there.
    files[4].1 = user.as_str();
    refused(&files, &["`cap`", "declare `limits`"]);
}

#[test]
fn the_toolchain_pin_of_a_dependency_has_a_warning() {
    let app = format!("{ON_LIB}{BUILD}");
    let pinned = format!("{BUILD}\n[mind]\nmindc-min = \"99.0.0\"\n");
    let admitted = format!("{BUILD}\n[mind]\nmindc-min = \"0.0.1\"\n");
    let helper = format!("{CAP_10}{CLAMP}");
    let mut files = vec![
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", APP_CLAMP),
        ("lib/Mind.toml", pinned.as_str()),
        ("lib/src/main.mind", LIB_MAIN),
        ("lib/src/helper.mind", helper.as_str()),
    ];
    let says = [
        "warning",
        "path dependency `helper`",
        "99.0.0",
        "0.11 refuses",
    ];
    gives_and_says(&files, 10, &says);
    files[2].1 = admitted.as_str();
    gives(&files, 10);
}

#[test]
fn a_c_source_of_a_dependency_is_refused_by_name_unless_the_project_lists_it() {
    let app = format!("{ON_LIB}{BUILD}");
    let lib = format!("{BUILD}\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"shim.c\"]\n");
    let own = format!(
        "{ON_LIB}{BUILD}\n[targets.cpu]\nbackend = \"cpu\"\n\
         native_sources = [\"../lib/shim.c\"]\n"
    );
    let mut files = vec![
        ("app/Mind.toml", app.as_str()),
        (
            "app/src/main.mind",
            "import helper;\npub fn main() -> i64 {\n    return add5(37);\n}\n",
        ),
        ("lib/Mind.toml", lib.as_str()),
        ("lib/shim.c", "long shim_add(long x) { return x + 5; }\n"),
        ("lib/src/main.mind", LIB_MAIN),
        (
            "lib/src/helper.mind",
            "extern \"C\" {\n    fn shim_add(x: i64) -> i64;\n}\n\
             pub fn add5(x: i64) -> i64 {\n    return shim_add(x);\n}\n",
        ),
    ];
    refused(&files, &["shim_add", "native_sources"]);
    files[0].1 = own.as_str();
    gives(&files, 42);
    // The twin: a declaration that no source uses needs no definition.
    files[0].1 = app.as_str();
    files[5].1 = "extern \"C\" {\n    fn shim_add(x: i64) -> i64;\n}\n\
                  pub fn add5(x: i64) -> i64 {\n    return x + 5;\n}\n";
    gives(&files, 42);
}

#[test]
fn a_std_module_of_the_project_replaces_the_bundled_one_without_a_source_list() {
    let main =
        "import std.regex;\n\npub fn main() -> i64 {\n    return regex.rx_kind_match();\n}\n";
    gives(
        &[
            ("app/Mind.toml", "[build]\nentry = \"main.mind\"\n"),
            ("app/main.mind", main),
            (
                "app/std/regex.mind",
                "pub fn rx_kind_match() -> i64 {\n    return 7;\n}\n",
            ),
        ],
        7,
    );
}

#[test]
fn two_modules_of_one_name_that_give_one_value_build() {
    let app = format!("{ON_LIB}{BUILD}");
    let helper = format!("import util;\n{CLAMP}");
    let mut files = vec![
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", APP_CLAMP),
        ("app/src/util.mind", CAP_10),
        ("lib/Mind.toml", BUILD),
        ("lib/src/main.mind", LIB_MAIN),
        ("lib/src/helper.mind", helper.as_str()),
        ("lib/src/deep/util.mind", CAP_10),
    ];
    gives(&files, 10);
    // A comment gives no value.
    let noted = format!("// The limit of this package.\n{CAP_10}");
    files[6].1 = noted.as_str();
    gives(&files, 10);
    // An import that takes no name can give no other value.
    files[2].1 = CAP_1000;
    files[5].1 = "import util;\npub fn clamp(x: i64) -> i64 {\n    return x - 39;\n}\n";
    gives(&files, 11);
}

#[test]
fn a_copy_of_a_nested_dependency_with_its_text_builds() {
    let app = format!("{ON_LIB}{BUILD}");
    let lib = format!("[dependencies]\nlimits = {{ path = \"../limits\" }}\n{BUILD}");
    let helper = format!("import limits;\n{CLAMP}");
    let files = [
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", APP_CLAMP),
        ("app/src/limits.mind", CAP_10),
        ("lib/Mind.toml", lib.as_str()),
        ("lib/src/main.mind", LIB_MAIN),
        ("lib/src/helper.mind", helper.as_str()),
        ("limits/Mind.toml", BUILD),
        ("limits/src/main.mind", LIB_MAIN),
        ("limits/src/limits.mind", CAP_10),
    ];
    gives(&files, 10);
}

#[test]
fn a_name_of_a_module_is_no_name_of_the_crate_root() {
    let app = format!("{ON_LIB}{BUILD}");
    let root = format!("pub fn area(r: i64) -> i64 {{\n    return 0 - r;\n}}\n{LIB_MAIN}");
    let files = [
        ("app/Mind.toml", app.as_str()),
        (
            "app/src/main.mind",
            "import helper;\npub fn main() -> i64 {\n    return twice(7);\n}\n",
        ),
        ("lib/Mind.toml", BUILD),
        ("lib/src/main.mind", root.as_str()),
        (
            "lib/src/shapes.mind",
            "pub fn area(r: i64) -> i64 {\n    return r * 3;\n}\n",
        ),
        (
            "lib/src/helper.mind",
            "import crate;\nimport crate.shapes;\npub fn twice(r: i64) -> i64 {\n    \
             return shapes.area(r) * 2;\n}\n",
        ),
    ];
    gives(&files, 42);
}

/// The value of `cap` in the own package comes from another file, which is no part of this build.
#[test]
fn a_module_that_reads_its_package_is_not_the_one_of_the_project() {
    let app = format!("{ON_LIB}{BUILD}");
    let helper = format!("import util;\n{CLAMP}");
    let mut files = vec![
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", APP_CLAMP),
        ("app/src/util.mind", CAP_10),
        ("lib/Mind.toml", BUILD),
        ("lib/src/main.mind", LIB_MAIN),
        ("lib/src/helper.mind", helper.as_str()),
        ("lib/src/deep/util.mind", "import limits;\n"),
        ("lib/src/limits.mind", CAP_1000),
    ];
    let needles = ["helper.mind", "imports `util`"];
    refused(&files, &needles);
    // One text in both packages, and each has a `limit` of its own.
    let cap = "pub fn cap() -> i64 {\n    return limit();\n}\n";
    let limit = |n: i64| format!("pub fn limit() -> i64 {{\n    return {n};\n}}\n");
    let (base, limits) = (limit(10), limit(1000));
    files[2].1 = cap;
    files[6].1 = cap;
    files[7].1 = limits.as_str();
    files.push(("app/src/base.mind", base.as_str()));
    refused(&files, &needles);
    // The build has no `limits`, so its private name takes nothing from the function of std.
    files.truncate(8);
    files[2].1 = CAP_10;
    files[5].1 = "import util;\nimport std.string;\npub fn clamp(x: i64) -> i64 {\n    \
                  return x - string_len(\"ab\");\n}\n";
    files[6].1 = "import limits;\n";
    files[7].1 = "fn string_len(s: String) -> i64 {\n    return 7;\n}\n";
    gives(&files, 48);
}
