// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name that is bound to a set or a map literal with no written type has the type that the keys
//! and the values tell.
//!
//! `let s = { 5, 6 }; for x in s { .. }` ended with a memory fault, `s.len()` and `s.length` were
//! refused. Each row is the same program as the one with the type written on the `let`.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test keyed_literal_type_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

const T: &str = "keyed_literal_type_run";

const ITEMS: &str = "fn has(s: set<i64>) -> i64 { if s.contains(5) { return 7; } return 0; }
fn low() -> u8 { return 250; }
struct P { x: i64 }
";

/// The literal, the type that can stand on the `let`, the rest of `main`, and its value.
const ROWS: &[(&str, &str, &str, i32)] = &[
    (
        "{ 5, }",
        "set<i64>",
        "let mut t = 0; for x in v { t = t + x; } return t;",
        5,
    ),
    (
        "{ 5, 6 }",
        "set<i64>",
        "let mut t = 0; for x in v { t = t + x; } return t;",
        11,
    ),
    (
        "{ 5, 6 }",
        "set<i64>",
        "return v.len() * 10 + v.contains(5);",
        21,
    ),
    (
        "{ 5, 6 }",
        "set<i64>",
        "v.add(7); return v.length * 10 + has(v);",
        37,
    ),
    (
        "{ 5, 6 }",
        "set<i64>",
        "v = { 7, 8, 9 }; return v.length * 10 + has(v);",
        30,
    ),
    (
        "{ 5: 1, 6: 2 }",
        "map<i64, i64>",
        "let mut t = 0; for k in v { t = t + k; } return t;",
        11,
    ),
    (
        "{ 5: 1, 6: 2 }",
        "map<i64, i64>",
        "return v.get(6) * 10 + v.length;",
        22,
    ),
    (
        "{ 5: 1, 6: 2 }",
        "map<i64, i64>",
        "v.insert(7, 3); return v.get(7) * 10 + v.length;",
        33,
    ),
    (
        "{ \"a\", \"bc\" }",
        "set<string>",
        "let mut t = 0; for k in v { t = t + string_len(k); } return t * 10 + v.len();",
        32,
    ),
    (
        "{ \"a\": 4, \"bc\": 5 }",
        "map<string, i64>",
        "let mut t = 0; for k in v { t = t + string_len(k); } return t * 10 + v.get(\"bc\");",
        35,
    ),
    (
        "{ 1: \"a\", 2: \"bcd\" }",
        "map<i64, string>",
        "let mut t = 0; for k in v { t = t + k; } return t * 10 + string_len(v.get(2));",
        33,
    ),
    (
        "{ low(), low() }",
        "set<u8>",
        "let mut t = 0; for x in v { t = t + (x as i64); } return t - 200;",
        50,
    ),
    (
        "{ 9223372036854775809: 4 }",
        "map<u64, i64>",
        "let mut t = 0; for k in v { if k > 5 { t = 1; } } return t * 10 + v.length;",
        11,
    ),
];

fn program(literal: &str, ty: Option<&str>, rest: &str) -> String {
    let ty = ty.map_or(String::new(), |ty| format!(": {ty}"));
    format!("{ITEMS}fn main() -> i64 {{\n    let mut v{ty} = {literal};\n    {rest}\n}}\n")
}

#[test]
fn a_literal_gives_its_name_the_type_that_can_be_written() {
    let mut wrong = Vec::new();
    for (i, (literal, ty, rest, want)) in ROWS.iter().enumerate() {
        for (form, ty) in [("written", Some(*ty)), ("open", None)] {
            let source = program(literal, ty, rest);
            match legs::mlir_exit(T, &format!("{form}_{i}"), &source) {
                Some(status) if status != *want => {
                    wrong.push(format!("{form} {literal} {rest}: {status}, not {want}"));
                }
                _ => {}
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A value that is no whole number and no text gives no type: the call stays refused by name.
#[test]
fn a_literal_of_records_gives_no_type() {
    let source = program("{ 1: P { x: 7 } }", None, "return v.length;");
    let (rc, out) = legs::check(T, "records_check", &source);
    assert_eq!(rc, 0, "{out}");
    let native = legs::native(T, "records", &source);
    assert!(!matches!(native, legs::Native::Ran(_)), "{native:?}");
}
