// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Programs with a path dependency that read no other module: the build and `mindc test` give
//! their value. Beside each form stands the near program that could read another one: it is
//! refused by name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test dep_imports_kept_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, mindc_bin};

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::TempDir;

/// `(path below the test folder, text)`; a `Mind.toml` text gets its `[package]` head here.
type Files<'a> = &'a [(&'a str, &'a str)];

const BUILD: &str = "[build]\nentry = \"src/main.mind\"\n";
const ON_LIB: &str = "[dependencies]\nlib = { path = \"../lib\" }\n\n[build]\n\
                      entry = \"src/main.mind\"\n";
const ON_BASE: &str = "[dependencies]\nbase = { path = \"../base\" }\n\n[build]\n\
                       entry = \"src/main.mind\"\n";
const EMPTY_MAIN: &str = "fn main() -> i64 { 0 }\n";
const APP_MAIN: &str = "import helper;\nfn main() -> i64 { run() }\n";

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

/// The executable ends with `expected`, and `mindc test` reads the same value.
#[track_caller]
fn gives(files: Files, expected: i32) {
    let td = TempDir::new().expect("tempdir");
    let out = build(td.path(), files);
    if !gate::compiled("dep_imports_kept_run", &out) {
        return;
    }
    let text = log(&out);
    assert!(out.status.success(), "{text}");
    let ran = Command::new(td.path().join("app/t")).status().expect("run");
    assert_eq!(ran.code(), Some(expected), "{text}");
    let main = td.path().join("app/src/main.mind");
    let body = fs::read_to_string(&main).expect("main");
    let test = |value: i32| {
        let row = format!("#[test]\nfn kept() {{\n    assert main() == {value}, \"value\";\n}}\n");
        fs::write(&main, format!("{body}{row}")).expect("write");
        mindc(td.path(), &["test", "src/main.mind"])
    };
    let right = test(expected);
    assert!(right.status.success(), "mindc test:\n{}", log(&right));
    let wrong = test(expected + 1);
    assert!(
        !wrong.status.success(),
        "a wrong value passed:\n{}",
        log(&wrong)
    );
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

/// `cap()` is 10 when the two lines are one subtraction, and -90 when each is a statement.
const ONE_LINE: &str = "pub fn cap() -> i64 {\n    { 100 } - 90\n}\n";
const TWO_LINES: &str = "pub fn cap() -> i64 {\n    { 100 }\n    - 90\n}\n";
const SHORT: &str = "pub fn cap() -> i64 { 10 }\n";
const LONG: &str = "pub fn cap() -> i64 {\n    10\n}\n";

#[test]
fn a_copy_of_a_module_with_other_line_breaks_is_that_module() {
    let mut files = vec![
        ("app/Mind.toml", ON_LIB),
        ("app/src/main.mind", APP_MAIN),
        ("app/src/util.mind", LONG),
        ("lib/Mind.toml", BUILD),
        ("lib/src/main.mind", EMPTY_MAIN),
        (
            "lib/src/helper.mind",
            "import util;\npub fn run() -> i64 { util.cap() + 1 }\n",
        ),
        ("lib/src/deep/util.mind", SHORT),
    ];
    gives(&files, 11);
    // With comments and empty lines too, and the long copy in the dependency.
    files[2].1 = "// The limit.\n\npub fn cap()\n    -> i64 { 10 } // ten\n";
    files[6].1 = LONG;
    gives(&files, 11);
    // Another value stays refused.
    files[2].1 = "pub fn cap() -> i64 {\n    1000\n}\n";
    refused(&files, &["imports `util`", "rename one of the two modules"]);
}

#[test]
fn a_line_break_that_changes_the_program_still_counts() {
    let mut files = vec![
        ("app/Mind.toml", ON_LIB),
        ("app/src/main.mind", APP_MAIN),
        ("app/src/util.mind", ONE_LINE),
        ("lib/Mind.toml", BUILD),
        ("lib/src/main.mind", EMPTY_MAIN),
        (
            "lib/src/helper.mind",
            "import util;\npub fn run() -> i64 { util.cap() + 101 }\n",
        ),
        ("lib/src/deep/util.mind", TWO_LINES),
    ];
    refused(&files, &["imports `util`", "rename one of the two modules"]);
    files[2].1 = TWO_LINES;
    gives(&files, 11);
}

#[test]
fn a_copy_of_a_nested_dependency_with_other_line_breaks_builds() {
    let mut files = vec![
        ("app/Mind.toml", ON_LIB),
        ("app/src/main.mind", APP_MAIN),
        ("app/src/limits.mind", LONG),
        ("lib/Mind.toml", ON_BASE),
        ("lib/src/main.mind", EMPTY_MAIN),
        (
            "lib/src/helper.mind",
            "import limits;\npub fn run() -> i64 { cap() + 101 }\n",
        ),
        ("base/Mind.toml", BUILD),
        ("base/src/main.mind", EMPTY_MAIN),
        ("base/src/limits.mind", SHORT),
    ];
    gives(&files, 111);
    files[2].1 = ONE_LINE;
    files[8].1 = TWO_LINES;
    refused(&files, &["`limits`", "declare `base`"]);
}

/// The crate root of `lib` declares `cap` and `vec_len`; its modules `limits` gives a `cap`.
const ROOT: &str = "pub fn cap() -> i64 { 1000 }\npub fn vec_len(x: i64) -> i64 { 1000 }\n\
                    pub fn only() -> i64 { 1000 }\nfn main() -> i64 { 0 }\n";

fn with_root<'a>(helper: &'a str) -> Vec<(&'a str, &'a str)> {
    vec![
        ("app/Mind.toml", ON_LIB),
        ("app/src/main.mind", APP_MAIN),
        ("lib/Mind.toml", BUILD),
        ("lib/src/main.mind", ROOT),
        ("lib/src/limits.mind", SHORT),
        ("lib/src/helper.mind", helper),
    ]
}

#[test]
fn a_name_that_another_import_gives_is_not_the_one_of_the_crate_root() {
    for helper in [
        "import crate;\nimport limits;\npub fn run() -> i64 { cap() + 1 }\n",
        "import limits.cap;\nimport crate;\npub fn run() -> i64 { cap() + 1 }\n",
        "import crate;\nuse std.vec;\npub fn run() -> i64 {\n    \
         let v: Vec = vec_push(vec_new(), 4)\n    vec_len(v) + 10\n}\n",
    ] {
        gives(&with_root(helper), 11);
    }
}

#[test]
fn a_name_of_the_crate_root_that_no_other_import_gives_stays_refused() {
    for (helper, name) in [
        // `limits` gives `cap` and no `only`.
        (
            "import crate;\nimport limits;\npub fn run() -> i64 { only() + 1 }\n",
            "`only`",
        ),
        // Written with `crate`, it is the one of the root whatever `limits` gives.
        (
            "import crate;\nimport limits;\npub fn run() -> i64 { crate.cap() + 1 }\n",
            "`cap`",
        ),
        // No import gives it.
        (
            "import crate;\nuse std.vec;\npub fn run() -> i64 { cap() + 1 }\n",
            "`cap`",
        ),
    ] {
        refused(&with_root(helper), &[name, "crate root"]);
    }
    // A module of this project alone is no module of the package of `lib`.
    let helper = "import crate;\nimport extra;\npub fn run() -> i64 { only() + 1 }\n";
    let mut files = with_root(helper);
    files.push(("app/src/extra.mind", "pub fn only() -> i64 { 200 }\n"));
    refused(&files, &["`only`", "crate root"]);
    // `lib` means its own `util`, which has no `cap`. The build takes the one of `base`.
    let helper = "import crate;\nimport util;\npub fn run() -> i64 { cap() + 1 }\n";
    let both = "[dependencies]\nlib = { path = \"../lib\" }\nbase = { path = \"../base\" }\n\n\
                [build]\nentry = \"src/main.mind\"\n";
    let mut files = with_root(helper);
    files[0].1 = both;
    files[2].1 = ON_BASE;
    // Without `limits`: no other file of `lib` declares `cap`.
    files.remove(4);
    files.push(("lib/src/deep/util.mind", "pub fn other() -> i64 { 1 }\n"));
    files.push(("base/Mind.toml", BUILD));
    files.push(("base/src/main.mind", EMPTY_MAIN));
    files.push(("base/src/util.mind", "pub fn cap() -> i64 { 200 }\n"));
    refused(&files, &["`cap`", "crate root"]);
}

/// `lib` declares `base`, the project does not; `base` has a `cap` of another value.
fn with_nested<'a>(helper: &'a str) -> Vec<(&'a str, &'a str)> {
    vec![
        ("app/Mind.toml", ON_LIB),
        ("app/src/main.mind", APP_MAIN),
        ("lib/Mind.toml", ON_BASE),
        ("lib/src/main.mind", EMPTY_MAIN),
        ("lib/src/limits.mind", SHORT),
        ("lib/src/helper.mind", helper),
        ("base/Mind.toml", BUILD),
        ("base/src/main.mind", EMPTY_MAIN),
        (
            "base/src/tools.mind",
            "pub fn cap() -> i64 { 1000 }\npub fn other() -> i64 { 1 }\n",
        ),
    ]
}

#[test]
fn a_name_that_another_import_gives_is_not_the_one_of_a_nested_dependency() {
    for helper in [
        "import tools;\nimport limits;\npub fn run() -> i64 { limits.cap() + 1 }\n",
        "import tools;\nimport limits;\npub fn run() -> i64 { cap() + 1 }\n",
        "import limits as near;\nimport tools;\npub fn run() -> i64 { near.cap() + 1 }\n",
    ] {
        gives(&with_nested(helper), 11);
    }
}

#[test]
fn a_name_that_only_the_nested_dependency_gives_stays_refused() {
    for (helper, name) in [
        (
            "import tools;\nimport limits;\npub fn run() -> i64 { other() + limits.cap() }\n",
            "`other`",
        ),
        (
            "import tools;\nimport limits;\npub fn run() -> i64 { tools.cap() + 1 }\n",
            "`cap`",
        ),
        (
            "import tools;\npub fn run() -> i64 { cap() + 1 }\n",
            "`cap`",
        ),
        // `tools` is a word of two imports: the name may be the nested one.
        (
            "import tools;\nimport limits as tools;\npub fn run() -> i64 { tools.cap() + 1 }\n",
            "`cap`",
        ),
    ] {
        refused(&with_nested(helper), &["declare `base`", name]);
    }
    // With a module `tools` in the project, the import takes that one: refused as before.
    let helper = "import tools;\nimport limits;\npub fn run() -> i64 { limits.cap() + 1 }\n";
    let mut files = with_nested(helper);
    files.push(("app/src/tools.mind", "pub fn cap() -> i64 { 200 }\n"));
    refused(&files, &["imports `tools`", "declare `base`"]);
}
