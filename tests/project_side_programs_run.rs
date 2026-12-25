// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The bench files of a project, the files that are no part of it, and `mindc run`.
//!
//! Each bench file is a program of its own: it does not change `Mind.toml` and it does not take
//! the place of the program of the project. A file that nothing imports does not change the
//! program in `check` or in `build`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir};

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const PACKAGE: &str = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n";

fn project(stem: &str, manifest: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir("side_programs").join(stem);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let manifest = format!("{PACKAGE}{manifest}");
    for (name, text) in files.iter().chain(&[("Mind.toml", manifest.as_str())]) {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        std::fs::write(path, text).expect("write project");
    }
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn has_line(out: &Output, line: &str) -> bool {
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .any(|l| l == line)
}

fn printing(n: i64) -> String {
    format!("pub fn main() -> i64 {{\n    print({n});\n    0\n}}\n")
}

#[test]
fn a_bench_file_is_a_program_of_its_own() {
    // No `entry` key: the line that names one is a comment.
    let manifest = "\n[build]\n# entry = \"src/main.mind\"\nbackend = \"mlir\"\n";
    let dir = project(
        "bench",
        manifest,
        &[
            ("src/main.mind", &printing(42)),
            ("bench/b.mind", &printing(2)),
            ("bench/a.mind", &printing(1)),
        ],
    );
    let before = std::fs::read(dir.join("Mind.toml")).expect("manifest");
    let built = mindc(&dir, &["build", "--release"]);
    if !gate::compiled("side_programs::bench", &built) {
        return;
    }
    let all = mindc(&dir, &["bench"]);
    assert!(all.status.success(), "{}", text(&all));
    assert!(has_line(&all, "1") && has_line(&all, "2"), "{}", text(&all));
    let one = mindc(&dir, &["bench", "--filter", "a"]);
    assert!(one.status.success(), "{}", text(&one));
    assert!(
        has_line(&one, "1") && !has_line(&one, "2"),
        "{}",
        text(&one)
    );
    assert_eq!(
        std::fs::read(dir.join("Mind.toml")).expect("manifest"),
        before
    );
    let program = Command::new(dir.join("target/release/p"))
        .output()
        .expect("the program of the project");
    assert!(has_line(&program, "42"), "{}", text(&program));
}

#[test]
fn a_bench_filter_without_a_bench_folder_is_an_error() {
    let dir = project(
        "nobench",
        "\n[build]\nentry = \"main.mind\"\nbackend = \"mlir\"\n",
        &[("main.mind", &printing(7))],
    );
    let out = mindc(&dir, &["bench", "--filter", "typo"]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    assert!(text(&out).contains("typo"), "{}", text(&out));
    let none = mindc(&dir, &["bench"]);
    assert!(none.status.success(), "{}", text(&none));
}

/// `check` and `build` accept the project and the program exits with `status`.
fn checks_and_exits(stem: &str, files: &[(&str, &str)], status: i32) {
    let dir = project(stem, "\n[build]\nentry = \"main.mind\"\n", files);
    let built = mindc(&dir, &["build", "--backend", "mlir", "--out", "p.bin"]);
    if !gate::compiled(&format!("side_programs::{stem}"), &built) {
        return;
    }
    let checked = mindc(&dir, &["check", "--no-fmt", "--no-lint"]);
    assert!(checked.status.success(), "{stem}: {}", text(&checked));
    let ran = Command::new(dir.join("p.bin")).output().expect("run");
    assert_eq!(ran.status.code(), Some(status), "{stem}: {}", text(&ran));
}

#[test]
fn a_file_that_nothing_imports_is_left_out_of_check_and_build() {
    checks_and_exits(
        "string_twin",
        &[
            (
                "main.mind",
                "import lib_a;\npub fn main() -> i64 {\n    lib_a.v()\n}\n",
            ),
            ("lib_a.mind", "pub fn v() -> i64 { return 3; }\n"),
            ("lib_b.mind", "pub fn v() -> string { return \"x\"; }\n"),
        ],
        3,
    );
}

#[test]
fn a_local_name_does_not_use_a_file() {
    checks_and_exits(
        "local_name",
        &[
            (
                "main.mind",
                "import lib_a;\npub fn main() -> i64 {\n    let total: i64 = lib_a.v();\n    total\n}\n",
            ),
            ("lib_a.mind", "pub fn v() -> i64 { return 1; }\n"),
            (
                "old.mind",
                "pub fn v() -> i64 { return 2; }\nfn total() -> i64 { return 3; }\n",
            ),
        ],
        1,
    );
}

#[test]
fn a_file_whose_extern_block_is_used_stays() {
    checks_and_exits(
        "extern_block",
        &[
            (
                "main.mind",
                "pub const VERSION: i64 = 2;\npub fn main() -> i64 {\n    return labs(0 - 5);\n}\n",
            ),
            (
                "ffi.mind",
                "extern \"C\" { fn labs(x: i64) -> i64 }\npub const VERSION: i64 = 1;\n",
            ),
        ],
        5,
    );
}

#[test]
fn run_gives_the_status_of_a_program_that_a_signal_stopped() {
    let manifest = "\n[build]\nentry = \"main.mind\"\nbackend = \"mlir\"\n";
    let crash =
        "pub fn main() -> i64 {\n    let p: i64 = 8;\n    print(__mind_load_i64(p));\n    0\n}\n";
    let dir = project("signal", manifest, &[("main.mind", crash)]);
    let built = mindc(&dir, &["build"]);
    if !gate::compiled("side_programs::signal", &built) {
        return;
    }
    let out = mindc(&dir, &["run"]);
    assert_eq!(out.status.code(), Some(139), "{}", text(&out));
    assert!(text(&out).contains("signal 11"), "{}", text(&out));
    let exits = "pub fn main() -> i64 {\n    3\n}\n";
    let dir = project("status", manifest, &[("main.mind", exits)]);
    let out = mindc(&dir, &["run"]);
    assert_eq!(out.status.code(), Some(3), "{}", text(&out));
}
