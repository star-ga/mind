// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The value of a string over lines on each route: `mindc test`, the MLIR executable and
//! `mindc check --fix`. The native back end refuses a raw line end in a string by name.
//!
//! Mutant that turns this file red: start each line outside of a string in the comment scan.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test comment_scan_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_native_refused, printed_text};
use common::{require_mindc, scratch_dir};
use std::process::Command;

/// The sum of `place * byte` over the string, so a changed byte changes the score.
const SCORE: &str = "import std.string;
fn score() -> i64 {
    let s: String = \"ab
http://xyz
// d \";
    let mut sum: i64 = 0;
    for i in 0..string_len(s) {
        sum = sum + (i + 1) * string_get_byte(s, i);
    }
    return sum % 251;
}
";

fn expected() -> i64 {
    let bytes = "ab\nhttp://xyz\n// d ".bytes();
    (1..).zip(bytes).map(|(n, b)| n * i64::from(b)).sum::<i64>() % 251
}

#[test]
fn a_string_over_lines_has_one_value_on_each_route() {
    assert_both("string_over_lines", SCORE, &[], expected());
}

#[test]
fn a_quote_in_a_character_literal_keeps_the_rest_of_the_line() {
    let main = "import std.string;\nfn score() -> i64 {\n    let q: i64 = '\"'; let s: String = \
                \"x//y\"; // \"\n    return q + string_len(s);\n}\n";
    assert_both("quote_character", main, &[], 38);
}

#[test]
fn print_writes_the_text_after_two_slashes() {
    let main = "fn score() -> i64 {\n    print(\"ab\nhttp://xyz\n\");\n    return 1;\n}\n";
    assert_native_refused("print_over_lines", main, "lane.string.raw_newline");
    let Some(out) = printed_text("print_over_lines", main) else {
        return;
    };
    assert!(out.starts_with("ab\nhttp://xyz\n"), "{out:?}");
}

#[test]
fn a_fix_of_trailing_blanks_keeps_the_blanks_of_a_string() {
    let dir = scratch_dir("comment_scan_fix");
    let file = dir.join("kept.mind");
    let kept = "fn f() -> i64 {\n    print(\"a \n// b\t\n\");\n    return 1;\n}\n";
    std::fs::write(&file, kept.replace("return 1;", "return 1;  ")).expect("write source");
    let fix = Command::new(require_mindc())
        .args(["check", "--fix", "kept.mind"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc check");
    let after = std::fs::read_to_string(&file).expect("read source");
    assert_eq!(after, kept, "{}", String::from_utf8_lossy(&fix.stderr));
}
