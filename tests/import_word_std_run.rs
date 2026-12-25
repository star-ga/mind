// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A word that std and a module of the program hold means the module, also where the manifest
//! lists the sources.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test
//!        import_word_std_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both};
use common::{require_mindc, scratch_dir};
use std::path::Path;
use std::process::{Command, Output};

/// `body` is the body of `score`; the two import lines are written in both orders.
fn both_orders(stem: &str, lines: [&str; 2], body: &str, modules: Modules, expected: i64) {
    let [first, second] = lines;
    for (order, head) in [
        ("ab", format!("{first}\n{second}\n")),
        ("ba", format!("{second}\n{first}\n")),
    ] {
        let main = format!("{head}fn score() -> i64 {{ {body} }}");
        assert_both(&format!("{stem}_{order}"), &main, modules, expected);
    }
}

/// A project whose manifest lists its sources: `src/detmath.mind` is read as `crate.src.detmath`.
fn listed_sources(stem: &str, head: &str, expected: i64) -> std::path::PathBuf {
    let dir = scratch_dir("import_word_sources").join(format!("{stem}-{expected}"));
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    std::fs::create_dir_all(dir.join("src")).expect("source folder");
    let put = |name: &str, text: &str| std::fs::write(dir.join(name), text).expect("write project");
    put(
        "Mind.toml",
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n\n\
         [targets.cpu]\nbackend = \"cpu\"\nsources = [\"main.mind\", \"src/detmath.mind\"]\n",
    );
    put(
        "src/detmath.mind",
        "pub fn pow(x: f64, y: f64) -> f64 { return 300.0; }\n",
    );
    put(
        "main.mind",
        &format!(
            "{head}fn score() -> i64 {{ return detmath.pow(2.0, 3.0) as i64 - 200; }}\n\
             fn main() -> i64 {{\n    return score();\n}}\n#[test]\nfn parity() {{\n    \
             let got: i64 = score();\n    assert got == {expected}, \"score\";\n}}\n"
        ),
    );
    dir
}

fn mindc_in(dir: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(require_mindc());
    command.args(args).current_dir(dir);
    command.output().expect("spawn mindc")
}

#[test]
fn a_word_is_whole_by_its_written_path_in_a_project_that_lists_its_sources() {
    for (stem, head) in [
        ("ab", "import std.detmath;\nimport detmath;\n"),
        ("ba", "import detmath;\nimport std.detmath;\n"),
    ] {
        let dir = listed_sources(stem, head, 100);
        let out = mindc_in(&dir, &["test", "main.mind"]);
        assert!(out.status.success(), "{stem}: mindc test\n{out:?}");
        let wrong = listed_sources(stem, head, 101);
        let out = mindc_in(&wrong, &["test", "main.mind"]);
        assert!(!out.status.success(), "{stem}: a wrong score\n{out:?}");
        let out = mindc_in(
            &dir,
            &[
                "build",
                "--backend",
                "mlir",
                "--emit=binary",
                "--no-cache",
                "--out=p.bin",
            ],
        );
        if !common::gate::compiled(&format!("import_word_sources::{stem}"), &out) {
            continue;
        }
        let ran = Command::new(dir.join("p.bin")).status().expect("run p.bin");
        assert_eq!(ran.code(), Some(100), "{stem}: the built program");
    }
}

/// `std.vec` beside an own `vec`, `std.detmath` beside another import named `detmath`, and an
/// own `detmath` that only passes `pow` on.
#[test]
fn a_word_that_std_and_a_module_of_the_program_hold_means_the_module() {
    let pow = "pub fn pow(x: f64, y: f64) -> f64 { return 300.0; }\n";
    let own = ("detmath", pow);
    both_orders(
        "row_detmath",
        ["import std.detmath;", "import detmath;"],
        "return detmath.pow(2.0, 3.0) as i64 - 200;",
        &[own],
        100,
    );
    let string = (
        "string",
        "pub fn string_push_capacity(x: i64, y: i64) -> i64 { return x * 100 + y; }\n",
    );
    both_orders(
        "row_string",
        ["import std.string;", "import string;"],
        "return string.string_push_capacity(3, 4) - 200;",
        &[string],
        104,
    );
    let vec = ("vec", "pub fn vec_len(n: i64) -> i64 { return n + 36; }\n");
    both_orders(
        "row_vec",
        ["import std.vec;", "import vec;"],
        "return vec.vec_len(5);",
        &[vec],
        41,
    );
    both_orders(
        "row_renamed",
        ["import std.detmath;", "import tools as detmath;"],
        "return detmath.pow(2.0, 3.0) as i64 - 200;",
        &[("tools", pow)],
        100,
    );
    let text = (
        "tools",
        "pub fn big_digit(c: i64, base: i64) -> i64 { return 300 + c; }\n",
    );
    both_orders(
        "row_renamed_text",
        ["import std.bignum_text;", "import tools as bignum_text;"],
        "return bignum_text.big_digit(55, 10) - 300;",
        &[text],
        55,
    );
    let passes: Modules = &[("detmath", "pub import z;\n"), ("z", pow)];
    both_orders(
        "row_passed_on",
        ["import std.detmath;", "import detmath;"],
        "return detmath.pow(2.0, 3.0) as i64 - 200;",
        passes,
        100,
    );
}
