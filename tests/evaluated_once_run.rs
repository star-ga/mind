// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The end of a range and the value of a `match` are evaluated one time, whatever they do. The
//! value of a `region` keeps the width and the sign of its type, also of a name that it only reads.
//!
//! Mutants: `must_hold` asks `calls` and not `acts`, and the first test is red; the region writes
//! an `i64` for its result, and the second test is red.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!        --test evaluated_once_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, printed_text};

const CELL: &str = "struct Cell { n: i64 }\n";

/// The body of `score`, which prints `want`.
const PRINTS: &[(&str, &str, &str)] = &[
    (
        "store_in_the_end",
        "let mut c: Cell = Cell { n: 0 }\n let mut s: i64 = 0\n \
         for i in 0..{ c.n = c.n + 1\n 3 } { s = s + i }\n print(c.n)\n print(s)",
        "1 3",
    ),
    (
        "print_in_the_end",
        "let mut s: i64 = 0\n for i in 0..{ print(7)\n 3 } { s = s + i }\n print(s)",
        "7 3",
    ),
    (
        "the_start_is_first",
        "for i in { print(5)\n 1 }..{ print(7)\n 3 } { print(i) }",
        "5 7 1 2",
    ),
    (
        "print_in_the_value_of_a_match",
        "let r = match { print(7)\n 3 } { 1 => 10, 2 => 20, 3 => 30, _ => 0 }\n print(r)",
        "7 30",
    ),
    (
        "store_in_the_value_of_a_match",
        "let mut c: Cell = Cell { n: 0 }\n \
         let r = match { c.n = c.n + 1\n c.n } { 5 => 10, 2 => 20, 1 => 30, _ => 0 }\n \
         print(r)\n print(c.n)",
        "30 1",
    ),
    // The twins: a pure end, and a condition, which runs before each round.
    (
        "a_pure_end",
        "let n: i64 = 3\n for i in 0..n { print(i) }",
        "0 1 2",
    ),
    (
        "a_condition",
        "let mut i: i64 = 0\n while i < { print(7)\n 2 } { i = i + 1 }\n print(i)",
        "7 7 7 2",
    ),
];

#[test]
fn an_end_and_the_value_of_a_match_run_one_time() {
    for (name, body, want) in PRINTS {
        let main = format!("{CELL}fn score() -> i64 {{\n {body}\n return 1\n}}\n");
        let Some(text) = printed_text(&format!("once_{name}"), &main) else {
            return;
        };
        let printed: Vec<&str> = text.split_whitespace().collect();
        assert_eq!(printed.join(" "), *want, "{name}");
    }
}

/// The lets, a value that a region gives, and the number that it is.
const WIDTHS: &[(&str, &str, &str, i64)] = &[
    (
        "u64_read",
        "let a: u64 = 1\n let h: u64 = a << 63\n region { h }",
        "(h >> 1) as i64",
        1 << 62,
    ),
    (
        "u64_value",
        "let a: u64 = 1\n let h: u64 = a << 63",
        "(region { h } >> 1) as i64",
        1 << 62,
    ),
    (
        "u32_read",
        "let a: u32 = 1\n let h: u32 = a << 31\n region { h }",
        "(h >> 1) as i64",
        1 << 30,
    ),
    (
        "i32_read",
        "let a: i32 = 1\n let h: i32 = a << 31\n region { h }",
        "(h >> 1) as i64",
        -(1 << 30),
    ),
    ("i64_read", "let h: i64 = -2\n region { h }", "h >> 1", -1),
    (
        "block_read",
        "let a: u64 = 1\n let h: u64 = a << 63\n { h }",
        "(h >> 1) as i64",
        1 << 62,
    ),
];

#[test]
fn a_region_keeps_the_width_and_the_sign_of_what_it_reads() {
    for (name, lets, value, want) in WIDTHS {
        let main = format!(
            "fn score() -> i64 {{\n {lets}\n let y: i64 = {value}\n \
             if y == ({want}) {{ return 1 }}\n return 2\n}}\n"
        );
        assert_both(&format!("region_{name}"), &main, &[], 1);
    }
}
