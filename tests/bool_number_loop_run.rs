// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `bool` that a loop carries is a number of 64 bits, as after an `if`.
//!
//! The name that a loop carries kept the kind `bool` when it already held another number, so
//! two such names met at one bit: `3 == 5` was true.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test bool_number_loop_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_both_true;

/// A name, the body of `name(a, b, c)` and its value for `(true, true, false)`.
type Form = (&'static str, &'static str, i64);

const DECLS: &str = "fn odd(n: i64, start: bool) -> bool {
 let mut t: bool = start
 for i in 0..n { t = !t }
 return t
}
";

/// Two names that start as a `bool`, each carried by a loop. Catches: they meet at one bit.
const TWO_NAMES: &[Form] = &[
    (
        "two_loop_eq",
        "let mut s: i64 = a\n let mut t: i64 = b\n for i in 0..2 { s = s + 1 }\n for j in 0..4 { t = t + 1 }\n if s == t { return 1 }\n return 0",
        0,
    ),
    (
        "two_loop_ne",
        "let mut s: i64 = a\n let mut t: i64 = b\n for i in 0..2 { s = s + 1\n t = t + 2 }\n if s != t { return 1 }\n return 0",
        1,
    ),
    (
        "two_loop_or",
        "let mut s: i64 = a\n let mut t: i64 = b\n for i in 0..2 { s = s + 1\n t = t + 2 }\n return s | t",
        7,
    ),
    (
        "two_loop_xor",
        "let mut s: i64 = a\n let mut t: i64 = b\n for i in 0..2 { s = s + 1\n t = t + 2 }\n return s ^ t",
        6,
    ),
    (
        "assign_two",
        "let mut s: i64 = a\n let mut t: i64 = b\n for i in 0..4 { s = i\n t = i + 2 }\n if s == t { return 1 }\n return 0",
        0,
    ),
];

/// A carried name beside a `bool` that no loop changes.
const BESIDE_A_BOOL: &[Form] = &[
    (
        "eq_param",
        "let mut s: i64 = a\n for i in 0..2 { s = s + 1 }\n if s == b { return 1 }\n return 0",
        0,
    ),
    (
        "ne_param",
        "let mut s: i64 = a\n for i in 0..2 { s = s + 1 }\n if s != b { return 1 }\n return 0",
        1,
    ),
    (
        "while_eq_let",
        "let m: i64 = b\n let mut s: i64 = a\n let mut i: i64 = 0\n while i < 2 { s = s + 1\n i = i + 1 }\n if s == m { return 1 }\n return 0",
        0,
    ),
    (
        "or_param",
        "let mut s: i64 = a\n for i in 0..1 { s = s + 1 }\n return s | b",
        3,
    ),
    (
        "xor_param",
        "let mut s: i64 = a\n for i in 0..2 { s = s + 1 }\n return s ^ b",
        2,
    ),
    (
        "copy_eq",
        "let mut s: i64 = a\n for i in 0..2 { s = s + 1 }\n let q: i64 = s\n let m: i64 = b\n if q == m { return 1 }\n return 0",
        0,
    ),
    (
        "not_eq",
        "let mut s: i64 = a\n for i in 0..2 { s = s + 1 }\n if !(s == b) { return 1 }\n return 0",
        1,
    ),
    (
        "asserted",
        "let mut s: i64 = a\n for i in 0..2 { s = s + 1 }\n assert s != b\n return s",
        3,
    ),
    (
        "param_only",
        "let mut s: i64 = a\n let mut i: i64 = 0\n while i < 2 { s = i + 2\n i = i + 1 }\n if s == b { return 1 }\n return 0",
        0,
    ),
    (
        "assign_eq",
        "let mut s: i64 = a\n for i in 0..4 { s = i }\n if s == b { return 1 }\n return 0",
        0,
    ),
    (
        "inside_the_loop",
        "let mut s: i64 = a\n let mut hits: i64 = 0\n for i in 0..4 { if s == b { hits = hits + 1 }\n s = s + 1 }\n return hits",
        1,
    ),
];

/// A comparison meets a carried name. Catches: a text that mlir-opt does not read.
const BESIDE_A_COMPARISON: &[Form] = &[
    (
        "sum_of_a_test",
        "let mut n: i64 = a\n for i in 0..6 { n = n + (i > 2) }\n return n",
        4,
    ),
    (
        "flag_and",
        "let mut ok: bool = a\n for i in 0..9 { ok = ok & (i < 20) }\n if ok { return 1 }\n return 0",
        1,
    ),
    (
        "flag_or",
        "let mut ok: bool = c\n for i in 0..9 { ok = ok | (i == 4) }\n if ok == true { return 1 }\n return 0",
        1,
    ),
    (
        "eq_test",
        "let x: i64 = 7\n let mut s: i64 = a\n for i in 0..2 { s = s + 1 }\n if s == (x > 1) { return 1 }\n return 0",
        0,
    ),
];

/// A loop that keeps a flag. Catches: the wider number changes what a flag says.
const FLAGS: &[Form] = &[
    (
        "toggle",
        "let mut t: bool = a\n for i in 0..3 { t = !t }\n if t == b { return 1 }\n return 0",
        0,
    ),
    (
        "and_param",
        "let mut ok: bool = a\n for i in 0..3 { ok = ok && b }\n if ok && !c { return 1 }\n return 0",
        1,
    ),
    (
        "set_in_an_if",
        "let mut ok: bool = c\n for i in 0..5 { if i == 3 { ok = b } }\n if ok != c { return 1 }\n return 0",
        1,
    ),
    (
        "left_and_continued",
        "let mut ok: bool = a\n let mut i: i64 = 0\n while ok { i = i + 1\n if i == 4 { ok = c\n continue } }\n return i * 10 + (ok as i64)",
        40,
    ),
    (
        "two_loops_deep",
        "let mut ok: bool = c\n for i in 0..2 { for j in 0..2 { ok = ok | b } }\n return (ok as i64) + 5",
        6,
    ),
    (
        "read_of_the_start",
        "let mut s: bool = a\n for i in 0..3 { s = s ^ a }\n if s == c { return a as i64 }\n return 9",
        1,
    ),
    ("returned", "if odd(3, a) == c { return 1 }\n return 0", 1),
];

/// `score()` is 1 when each form gives its value, else 10 and the number of the first that does not.
fn program(forms: &[Form]) -> String {
    let mut text = DECLS.to_string();
    let mut checks = String::new();
    for (n, (name, body, want)) in forms.iter().enumerate() {
        text.push_str(&format!(
            "fn form_{name}(a: bool, b: bool, c: bool) -> i64 {{\n {body}\n}}\n"
        ));
        checks.push_str(&format!(
            " if form_{name}(true, true, false) != {want} {{ return {} }}\n",
            10 + n
        ));
    }
    format!("{text}fn score() -> i64 {{\n{checks} return 1\n}}\n")
}

#[test]
fn two_carried_names_meet_as_numbers() {
    assert_both_true("bool_loop_two", &program(TWO_NAMES), &[]);
}

#[test]
fn a_carried_name_beside_a_bool_is_a_number() {
    assert_both_true("bool_loop_beside", &program(BESIDE_A_BOOL), &[]);
}

#[test]
fn a_carried_name_beside_a_comparison_builds() {
    assert_both_true("bool_loop_test", &program(BESIDE_A_COMPARISON), &[]);
}

#[test]
fn a_carried_flag_keeps_its_value() {
    assert_both_true("bool_loop_flags", &program(FLAGS), &[]);
}
