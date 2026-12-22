// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call with a wrong number of arguments is refused in every place that holds an expression.
//!
//! Before, the body of a `while` was not checked: `c = f(1, 2)` for a function of three
//! parameters passed `mindc check`, built, and ran on an undefined third argument.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test call_arity_places_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_wrong_program};

/// Place, and the statements with `{C}` where the call stands.
const PLACES: &[(&str, &str)] = &[
    ("let", "c = 1; let v: i64 = {C}; c = v;"),
    ("while", "while c == 0 { c = {C}; }"),
    ("while_condition", "while {C} == 0 { c = 1; }"),
    ("for", "for i in 0..1 { c = {C}; }"),
    ("for_bound", "for i in 0..{C} { c = c + 1; }"),
    (
        "each",
        "let xs: array<i64> = [1, 2]; for x in xs { c = {C}; }",
    ),
    ("if", "if c == 0 { c = {C}; }"),
    ("if_condition", "if {C} == 0 { c = 1; }"),
    ("else", "if c == 1 { c = 2; } else { c = {C}; }"),
    (
        "nested",
        "while c == 0 { if c == 0 { for i in 0..1 { c = {C}; } } }",
    ),
    ("match_arm", "c = match c { 0 => {C}, _ => 1, };"),
    ("match_scrutinee", "c = match {C} { 0 => 2, _ => 1, };"),
    ("block", "let v: i64 = { let q: i64 = 1; {C} + q }; c = v;"),
    ("region", "region { let q: i64 = {C}; }"),
    ("argument", "while c == 0 { c = one({C}); }"),
    ("operand", "while c == 0 { c = 1 + 2 * {C}; }"),
    (
        "field",
        "let mut p = P { a: 1 }; while c == 0 { p.a = {C}; c = 1; }",
    ),
    (
        "literal_field",
        "while c == 0 { let p = P { a: {C} }; c = p.a; }",
    ),
    (
        "element",
        "let mut a: [i64; 2] = [1, 2]; while c == 0 { a[0] = {C}; c = 1; }",
    ),
    (
        "index",
        "let a: [i64; 2] = [1, 2]; while c == 0 { c = a[{C}]; }",
    ),
    ("return", "while c == 0 { return {C}; }"),
    ("cast", "while c == 0 { c = ({C} as i32) as i64; }"),
];

fn main_of(call: &str, body: &str) -> String {
    let body = body.replace("{C}", call);
    format!(
        "import lib_a;\nstruct P {{ a: i64 }}\nfn one(x: i64) -> i64 {{ return x; }}\n\
         fn own(a: i64, b: i64) -> i64 {{ return a + b; }}\n\
         fn score() -> i64 {{ let mut c: i64 = 0; {body} return c; }}"
    )
}

const LIB: &str = "pub fn sum(a: i64, b: i64, c: i64) -> i64 { return a + 10 * b + 100 * c; }";

#[test]
fn a_wrong_number_of_arguments_is_refused_in_every_place() {
    for (place, body) in PLACES {
        for (kind, call) in [
            ("missing", "lib_a.sum(1, 2)"),
            ("bare", "sum(1, 2)"),
            ("extra", "lib_a.sum(1, 2, 3, 4)"),
            ("local", "own(1)"),
        ] {
            let main = main_of(call, body);
            assert_wrong_program(
                &format!("{place}_{kind}"),
                &main,
                &[("lib_a", LIB)],
                "E2005",
            );
        }
    }
}

/// The right number is accepted in the place that was not checked.
#[test]
fn the_right_number_runs_in_a_loop() {
    let main = main_of("lib_a.sum(1, 2, 0)", "while c == 0 { c = {C}; }");
    assert_both("arity_right", &main, &[("lib_a", LIB)], 21);
}
