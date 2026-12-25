// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which files of a project are translation units: a nested `target` folder is
//! program source, a hidden file is not, a `.mind` link is a module under its
//! own name, and a test file imports the modules of the root `tests` folder.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir};

use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn project(stem: &str, entry: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir("project_source_set").join(stem);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let manifest =
        format!("[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"{entry}\"\n");
    for (name, text) in files.iter().chain(&[("Mind.toml", manifest.as_str())]) {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        std::fs::write(path, text).expect("write project");
    }
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(require_mindc());
    command.args(args).current_dir(dir);
    command.output().expect("spawn mindc")
}

fn text(out: &Output) -> String {
    let (stdout, stderr) = (&out.stdout, &out.stderr);
    format!(
        "{}{}",
        String::from_utf8_lossy(stdout),
        String::from_utf8_lossy(stderr)
    )
}

/// The MLIR executable of `dir` exits with `expected`.
fn assert_exit(stem: &str, dir: &Path, expected: i32) {
    let args = [
        "build",
        "--backend",
        "mlir",
        "--emit=binary",
        "--no-cache",
        "--out=p.bin",
    ];
    let out = mindc(dir, &args);
    if !gate::compiled(&format!("project_source_set::{stem}"), &out) {
        return;
    }
    let ran = Command::new(dir.join("p.bin")).output().expect("run");
    assert_eq!(ran.status.code(), Some(expected), "{stem}: {}", text(&ran));
}

fn main_of(import: &str, call: &str) -> String {
    format!("{import}\nfn main() -> i64 {{\n    return {call};\n}}\n")
}

#[test]
fn a_nested_target_folder_is_program_source() {
    let main = main_of("import target.limits;", "limits.cap()");
    let dir = project(
        "nested_target",
        "src/main.mind",
        &[
            ("src/main.mind", &main),
            (
                "src/limits.mind",
                "pub fn cap() -> i64 {\n    return 8;\n}\n",
            ),
            (
                "src/target/limits.mind",
                "pub fn cap() -> i64 {\n    return 64;\n}\n",
            ),
        ],
    );
    assert_exit("nested_target", &dir, 64);
}

#[test]
fn a_link_is_a_module_under_its_own_name() {
    let main = main_of("import net;", "net.mtu()");
    let dir = project(
        "link_name",
        "src/main.mind",
        &[
            ("src/main.mind", &main),
            (
                "src/os/net_linux.mind",
                "pub fn mtu() -> i64 {\n    return 150;\n}\n",
            ),
            (
                "src/os/net_mac.mind",
                "pub fn mtu() -> i64 {\n    return 140;\n}\n",
            ),
        ],
    );
    symlink("os/net_linux.mind", dir.join("src/net.mind")).expect("link");
    assert_exit("link_name", &dir, 150);
}

/// `mindc check`, the MLIR executable and `mindc test` of `dir` agree on `expected`.
fn assert_all(stem: &str, dir: &Path, expected: i32) {
    let out = mindc(dir, &["check", "--no-fmt", "--no-lint"]);
    assert!(out.status.success(), "{stem}: {}", text(&out));
    assert_exit(stem, dir, expected);
    let out = mindc(dir, &["test"]);
    assert!(out.status.success(), "{stem}: {}", text(&out));
}

/// Mutant: each of the two module names of one file gets an object of its own, so each function of
/// that file is defined twice and the link fails.
#[test]
fn a_link_and_its_imported_target_define_the_functions_once() {
    let main = "import tool;\nimport real;\n\nfn main() -> i64 {\n    \
        return tool.f() * 10 + real.f() + tool.h() + real.g() - 9 + \
        tool.sha256(3) + real.sha256(4) - 7;\n}\n\n\
        #[test]\nfn t() {\n    assert main() == 77\n}\n";
    let file = "fn seven() -> i64 {\n    return 7;\n}\npub fn f() -> i64 {\n    return seven();\n}\n\
        pub fn g() -> i64 {\n    return 4;\n}\npub fn h() -> i64 {\n    return 5;\n}\n\
        pub fn sha256(x: i64) -> i64 {\n    return x;\n}\n\n\
        #[test]\nfn own() {\n    assert seven() == 7\n}\n";
    let dir = project(
        "link_twin",
        "src/main.mind",
        &[("src/main.mind", main), ("src/real.mind", file)],
    );
    symlink("real.mind", dir.join("src/tool.mind")).expect("link");
    assert_all("link_twin", &dir, 77);
}

/// The same for two links to one file that no import names by its own path.
#[test]
fn two_links_to_one_file_define_its_functions_once() {
    let main = "import tool;\nimport net;\n\nfn main() -> i64 {\n    \
        return tool.mtu() + net.mtu() + tool.one() + net.two() - 3;\n}\n\n#[test]\nfn t() {\n    assert main() == 42\n}\n";
    let dir = project(
        "link_twins",
        "src/main.mind",
        &[
            ("src/main.mind", main),
            (
                "src/os/linux.mind",
                "pub fn mtu() -> i64 {\n    return 21;\n}\npub fn one() -> i64 {\n    return 1;\n}\n\
                 pub fn two() -> i64 {\n    return 2;\n}\n",
            ),
        ],
    );
    symlink("os/linux.mind", dir.join("src/net.mind")).expect("link");
    symlink("os/linux.mind", dir.join("src/tool.mind")).expect("link");
    assert_all("link_twins", &dir, 42);
}

#[test]
fn a_hidden_name_is_no_source() {
    let main = main_of("", "42");
    let dir = project(
        "hidden",
        "src/main.mind",
        &[("src/main.mind", &main), ("src/.old.mind", &main)],
    );
    symlink("user@host.1:1", dir.join("src/.#main.mind")).expect("lock link");
    let out = mindc(&dir, &["check", "--no-fmt", "--no-lint"]);
    assert!(out.status.success(), "{}", text(&out));
    assert_exit("hidden", &dir, 42);
}

#[test]
fn a_hidden_entry_is_still_the_program() {
    let main = main_of("", "41");
    let dir = project("hidden_entry", ".main.mind", &[(".main.mind", &main)]);
    assert_exit("hidden_entry", &dir, 41);
}

#[test]
fn a_test_file_imports_a_module_of_the_tests_folder() {
    let main = main_of("", "1");
    let test = "import tests.fix;\n\n#[test]\nfn t() {\n    assert fix.three() == 3\n}\n";
    let dir = project(
        "test_module",
        "main.mind",
        &[
            ("main.mind", &main),
            (
                "tests/fix.mind",
                "import tests.more;\npub fn three() -> i64 {\n    return more.one() + 2;\n}\n",
            ),
            (
                "tests/more.mind",
                "pub fn one() -> i64 {\n    return 1;\n}\n",
            ),
            ("tests/t.mind", test),
        ],
    );
    let out = mindc(&dir, &["test", "tests/t.mind"]);
    let log = text(&out);
    assert!(out.status.success(), "{log}");
    assert!(log.contains("1 passed"), "{log}");
    // The build leaves the `tests` folder out, so the program cannot name it.
    assert_exit("test_module", &dir, 1);
}

/// `mindc check` with no path reads the set that the build compiles. A `lib.mind` beside the entry
/// that no import names is no fault of the program.
#[test]
fn check_takes_a_module_with_the_name_of_the_crate_root() {
    let entry = main_of("import geo.shape;", "shape.area()");
    let shape = "pub fn area() -> i64 {\n    return 6;\n}\n";
    let check = ["check", "--no-fmt", "--no-lint"];
    // The twin: a `mod.mind` in a folder is the module of that folder.
    let files = [
        ("src/main.mind", entry.as_str()),
        ("src/geo/shape.mind", shape),
        (
            "src/geo/mod.mind",
            "pub fn sides() -> i64 {\n    return 4;\n}\n",
        ),
    ];
    let dir = project("check_reserved", "src/main.mind", &files);
    let out = mindc(&dir, &check);
    assert!(out.status.success(), "{}", text(&out));
    std::fs::write(dir.join("src/lib.mind"), shape).expect("write");
    let out = mindc(&dir, &check);
    assert!(out.status.success(), "{}", text(&out));
}

/// `import std.<m>` names the project's own `std/<m>.mind`, which stays in the build.
#[test]
fn a_std_module_of_the_project_is_never_left_out() {
    let main = main_of("import std.regex;", "regex.rx_kind_match()");
    let module = "pub fn rx_kind_match() -> i64 {\n    return 7;\n}\n";
    let dir = project(
        "project_std",
        "src/main.mind",
        &[
            ("src/main.mind", &main),
            ("src/std/regex.mind", module),
            (
                "src/old.mind",
                "pub fn rx_kind_match() -> i64 {\n    return 9;\n}\n",
            ),
        ],
    );
    assert_exit("project_std", &dir, 7);
}

/// A local of one function does not hide what another function of the file reads.
#[test]
fn a_local_of_one_function_keeps_the_sibling_that_another_reads() {
    let main = "const TAG: i64 = 2;\nfn other() -> i64 {\n    let LIMIT: i64 = 1;\n    \
                return LIMIT;\n}\nfn main() -> i64 {\n    return LIMIT + other();\n}\n";
    let dir = project(
        "local_elsewhere",
        "src/main.mind",
        &[
            ("src/main.mind", main),
            (
                "src/limits.mind",
                "pub const LIMIT: i64 = 30;\npub const TAG: i64 = 1;\n",
            ),
        ],
    );
    assert_exit("local_elsewhere", &dir, 31);
}
