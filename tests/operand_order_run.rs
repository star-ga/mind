// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An operand that assigns an outer variable, in the MLIR executable and in `mindc test`.
//!
//! The operands of an expression run from left to right (language.md, "Evaluation order"), so
//! `{ s = 5; 2 } + s` is 7. Before, the build read the old `s` in the right operand and gave 3,
//! and `mindc test` lost the assignment.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test operand_order_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

#[path = "operand_order_run/blocks.rs"]
mod blocks;
#[path = "operand_order_run/build_once.rs"]
mod build_once;
mod common;
#[path = "operand_order_run/random.rs"]
mod random;
#[path = "operand_order_run/region_stores.rs"]
mod region_stores;
#[path = "operand_order_run/region_stores_kept.rs"]
mod region_stores_kept;
#[path = "operand_order_run/region_stores_near.rs"]
mod region_stores_near;
#[path = "operand_order_run/scopes.rs"]
mod scopes;

use common::project_parity::{assert_both, assert_refused};

#[test]
fn an_assignment_in_an_operand_reaches_the_operands_after_it() {
    let rows = [
        ("binary", "let r = { s = 5; 2 } + s; return s * 10 + r;", 57),
        ("before", "let r = s + { s = 5; 2 }; return s * 10 + r;", 53),
        (
            "argument",
            "let r = g({ s = 5; s + 1 }); return s * 10 + r;",
            56,
        ),
        ("arguments", "return g3(s, { s = 5; 2 }, s);", 125),
        (
            "if_value",
            "let r = if s > 0 { s = 5; 2 } else { 3 }; return s * 10 + r;",
            52,
        ),
        (
            "match_value",
            "let r = match s { 1 => { s = 5; 2 }, _ => 3, }; return s * 10 + r;",
            52,
        ),
        (
            "if_operand",
            "let r = (if s > 0 { s = 5; 2 } else { 3 }) + s; return s * 10 + r;",
            57,
        ),
        ("return", "return { s = 5; 2 } * s;", 10),
        (
            "condition",
            "if { s = 5; 2 } + s == 7 { return s; } return 0;",
            5,
        ),
        ("assign", "s = { s = 5; 2 } + s; return s;", 7),
        (
            "index",
            "let a: [i64; 3] = [4, 5, 6]; return a[{ s = 2; 1 }] * 10 + a[s];",
            56,
        ),
        (
            "and",
            "if s > 0 && { s = 5; 2 } + s == 7 { return s; } return 0;",
            5,
        ),
        (
            "and_skips",
            "if s > 9 && { s = 5; 2 } + s == 7 { return 0; } return s;",
            1,
        ),
        (
            "or_skips",
            "if s > 0 || { s = 5; 2 } + s == 7 { return s; } return 0;",
            1,
        ),
        (
            "while",
            "while { s = s + 1; s } < 4 { let q: i64 = s; } return s;",
            4,
        ),
        (
            "struct",
            "let p = P { a: { s = 5; 2 }, b: s }; return p.a * 10 + p.b;",
            25,
        ),
        ("local", "return g3({ let s: i64 = 2; s }, s, 2);", 212),
    ];
    for (name, body, want) in rows {
        let main = format!(
            "struct P {{ a: i64, b: i64 }}\nfn g(x: i64) -> i64 {{ return x; }}\n\
             fn g3(a: i64, b: i64, c: i64) -> i64 {{ return a * 100 + b * 10 + c; }}\n\
             fn score() -> i64 {{ let mut s: i64 = 1; {body} }}"
        );
        assert_both(name, &main, &[], want);
    }
}

/// A value that assigns a variable, bound by an assignment in a loop, or one branch deeper. The
/// score is `a * 10 + b` of `while c < 3 { c = c + 1; BODY }` with `a = 2` and `b = 1`.
#[test]
fn an_assignment_in_the_value_of_an_assignment_reaches_the_next_iteration() {
    let nested = "(if a <= a { (if c != a { a = 17; 4 } else { 9 }) } else { c })";
    let rows = [
        ("if", "b = if c != a { a = 17; 4 } else { 9 };", 174),
        (
            "if_continue",
            "b = if c != a { a = 17; 4 } else { 9 }; continue;",
            174,
        ),
        ("block", "b = { a = 17; 4 };", 174),
        ("match", "b = match c { 1 => { a = 17; 4 }, _ => a, };", 187),
        ("nested", &format!("b = {nested};"), 174),
        ("nested_let", &format!("let v = {nested}; b = v;"), 174),
        ("operand", "b = { a = a + 5; 1 } + a - 14;", 174),
        ("itself", "a = if c > 2 { a = 12; 5 + a } else { a };", 171),
        (
            "inner_loop",
            "let mut i: i64 = 0; while i < 1 { i = i + 1; b = if c != a { a = 17; 4 } else { 9 }; }",
            174,
        ),
        (
            "in_branch",
            "if c > 0 { b = if c != a { a = 17; 4 } else { 9 }; }",
            174,
        ),
        (
            "range",
            "for i in 0..2 { b = if c != a { a = 17; 4 } else { 9 }; }",
            174,
        ),
        // `d` starts as `a`: the carried variable must not share the value of its source.
        (
            "alias",
            "b = if c == 1 { d = 9; d - a } else { d - a - 3 };",
            24,
        ),
    ];
    for (name, body, want) in rows {
        let main = format!(
            "fn score() -> i64 {{ let mut a: i64 = 2; let mut b: i64 = 1; let mut c: i64 = 0; \
             let mut d: i64 = a; while c < 3 {{ c = c + 1; {body} }} return a * 10 + b; }}"
        );
        assert_both(&format!("carried_{name}"), &main, &[], want);
    }
    let main = format!(
        "fn score() -> i64 {{ let mut a: i64 = 2; let c: i64 = 1; let b: i64 = {nested}; return a * 10 + b; }}"
    );
    assert_both("carried_no_loop", &main, &[], 174);
}

/// A `region` block carries an assignment to one outer variable out, on both engines. Before,
/// the variable kept its old value. A region that assigns two is a refusal in the build.
#[test]
fn an_assignment_in_a_region_reaches_the_code_after_it() {
    let rows = [
        (
            "region_one",
            "let mut r: i64 = 0; region { r = 7; } return r;",
            7,
        ),
        (
            "region_if",
            "let mut r: i64 = 0; region { if r == 0 { r = 4; } } return r;",
            4,
        ),
        (
            "region_value",
            "let v: i64 = region { let a: i64 = 3; a + 1 }; return v;",
            4,
        ),
        (
            "region_loop",
            "let mut r: i64 = 0; let mut i: i64 = 0; while i < 3 { region { r = r + i; } i = i + 1; } return r;",
            3,
        ),
    ];
    for (name, body, want) in rows {
        assert_both(name, &format!("fn score() -> i64 {{ {body} }}"), &[], want);
    }
    let two = "fn score() -> i64 { let mut r: i64 = 0; let mut q: i64 = 1; region { r = 7; q = 8; } return r + q; }";
    let why = ["E6009", "region that assigns several outer variables"];
    assert_refused("region_two", two, &[], &why);
}
