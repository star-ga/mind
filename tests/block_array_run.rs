// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Fixed arrays and comparisons at the edges of nested blocks, and an executable without
//! `fn main`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_both;
use common::{gate, require_mindc, scratch_dir};

use std::process::Command;

/// The executable of `source`, which has no `fn main`, exits with `expected`.
fn assert_script(stem: &str, source: &str, expected: i32) {
    let dir = scratch_dir("block_array").join(stem);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    std::fs::write(dir.join("main.mind"), source).expect("write program");
    let exe = dir.join("p.bin");
    let _ = std::fs::remove_file(&exe);
    let out = Command::new(require_mindc())
        .args(["build", "main.mind", "--backend", "mlir", "--emit=binary"])
        .arg("--no-cache")
        .arg(format!("--out={}", exe.display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    if !gate::compiled(&format!("block_array::{stem}"), &out) {
        return;
    }
    let ran = Command::new(&exe).output().expect("run the executable");
    assert_eq!(ran.status.code(), Some(expected), "{stem}: exit status");
}

#[test]
fn an_executable_of_functions_only_starts_and_exits_with_zero() {
    let fns = "fn a() -> i64 {\n    1\n}\nfn b() -> i64 {\n    2\n}\nfn c() -> i64 {\n    \
               3\n}\nfn d() -> i64 {\n    4\n}\n";
    assert_script("functions", fns, 0);
}

#[test]
fn an_executable_of_four_statements_gives_the_last_value() {
    assert_script("script", "let a = 1\nlet b = 2\nlet c = 3\n40\n", 40);
}

#[test]
fn an_array_named_in_a_branch_that_gives_no_value() {
    let cases = [
        (
            "if_without_else",
            "fn score() -> i64 {\n    let x: i64 = 1;\n    if x == 1 {\n        \
             let v: [i64; 2] = [2, 3];\n    }\n    return 7;\n}",
            7,
        ),
        (
            "match_arm",
            "fn score() -> i64 {\n    let x: i64 = 1;\n    match x {\n        \
             1 => { let v: [i64; 2] = [2, 3]; },\n        _ => { },\n    }\n    return 7;\n}",
            7,
        ),
        (
            "assigned_outer_array",
            "fn score() -> i64 {\n    let x: i64 = 1;\n    let mut v: [i64; 2] = [1, 2];\n    \
             if x == 1 {\n        v = [2, 3];\n    }\n    return v[1];\n}",
            3,
        ),
        (
            "hides_an_outer_number",
            "fn score() -> i64 {\n    let v: i64 = 4;\n    let x: i64 = 1;\n    if x == 1 {\n        \
             let v: [i64; 2] = [5, 6];\n    }\n    return v;\n}",
            4,
        ),
        (
            "arms_in_a_loop",
            "fn pick(x: i64) -> i64 {\n    let mut i: i64 = 0;\n    let mut s: i64 = 0;\n    \
             while i < 3 {\n        if x == 1 {\n            let v: [i64; 2] = [2, 3];\n            \
             s = s + v[1];\n        } else if x == 2 {\n            \
             let w: [i32; 3] = [2, 3, 4];\n        } else {\n            s = s + 1;\n        }\n        \
             i = i + 1;\n    }\n    return s;\n}\n\
             fn score() -> i64 {\n    return pick(1) * 10 + pick(0) + pick(2);\n}",
            93,
        ),
    ];
    for (stem, source, expected) in cases {
        assert_both(stem, source, &[], expected);
    }
}

#[test]
fn an_array_value_beside_a_branch_that_returns_or_gives_one() {
    let one_returns = "fn pick(x: i64) -> i64 {\n    \
         let y: [i64; 2] = if x == 1 { [5, 6] } else { return 0 };\n    return y[1];\n}\n\
         fn score() -> i64 {\n    return pick(1) * 10 + pick(2);\n}";
    assert_both("one_returns", one_returns, &[], 60);
    let both_give = "fn pick(c: i64, p: [i64; 2]) -> i64 {\n    \
         let y: [i64; 2] = if c == 1 { p } else { [1, 2] };\n    return y[1];\n}\n\
         fn score() -> i64 {\n    return pick(1, [7, 8]) * 10 + pick(0, [7, 8]);\n}";
    assert_both("both_give", both_give, &[], 82);
}

#[test]
fn a_loop_carries_a_comparison_assigned_in_its_body() {
    let cases = [
        (
            "back_edge",
            "fn score() -> i64 {\n    let mut b: bool = true;\n    let mut i: i64 = 0;\n    \
             while i < 3 {\n        b = i < 1;\n        i = i + 1;\n    }\n    \
             if b { return 1; }\n    return 2;\n}",
            2,
        ),
        (
            "break_edge",
            "fn score() -> i64 {\n    let mut b: bool = false;\n    let mut i: i64 = 0;\n    \
             while i < 3 {\n        b = i < 1;\n        i = i + 1;\n        break;\n    }\n    \
             if b { return 1; }\n    return 2;\n}",
            1,
        ),
        (
            "continue_edge",
            "fn score() -> i64 {\n    let mut b: bool = false;\n    let mut i: i64 = 0;\n    \
             while i < 3 {\n        i = i + 1;\n        b = i < 2;\n        \
             if i < 3 { continue; }\n    }\n    if b { return 1; }\n    return 2;\n}",
            2,
        ),
    ];
    for (stem, source, expected) in cases {
        assert_both(stem, source, &[], expected);
    }
}
