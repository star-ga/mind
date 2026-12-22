// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declared type of a value, by source, type and use: one row is one program.
//!
//! A row takes a value `v` of a type from one source (a constant, a field, a payload, a call of
//! another module ..), uses it in one operation, and compares the result with a number computed
//! by hand below. Each program runs in the MLIR executable and in `mindc test`, and the native
//! back end builds the same value or refuses the program by name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test int_types_table_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "int_types_table_run/values.rs"]
mod values;
use common::project_parity::{assert_both_true, assert_build, assert_native_equal_or_refused};

/// A type and the numbers that its uses give, computed by hand.
struct Type {
    name: &'static str,
    /// The source text of the largest value.
    top: &'static str,
    /// The source text of -1 at this type: the largest value of an unsigned type.
    minus: &'static str,
    /// `top / 2` and `top >> 1`.
    half: &'static str,
    /// `top % 10`.
    rest: &'static str,
    /// `(top + 1) / 2`: the sum wraps at 8, 16, 32 or 64 bits.
    wrapped: &'static str,
    unsigned: bool,
}

const TYPES: &[Type] = &[
    Type {
        name: "u8",
        top: "255",
        minus: "255",
        half: "127",
        rest: "5",
        wrapped: "0",
        unsigned: true,
    },
    Type {
        name: "i8",
        top: "127",
        minus: "0 - 1",
        half: "63",
        rest: "7",
        wrapped: "0 - 64",
        unsigned: false,
    },
    Type {
        name: "i32",
        top: "2147483647",
        minus: "0 - 1",
        half: "1073741823",
        rest: "7",
        wrapped: "0 - 1073741824",
        unsigned: false,
    },
    Type {
        name: "u32",
        top: "4294967295",
        minus: "4294967295",
        half: "2147483647",
        rest: "5",
        wrapped: "0",
        unsigned: true,
    },
    Type {
        name: "u64",
        top: "0 - 1",
        minus: "0 - 1",
        half: "9223372036854775807",
        rest: "5",
        wrapped: "0",
        unsigned: true,
    },
    Type {
        name: "i64",
        top: "9223372036854775807",
        minus: "0 - 1",
        half: "4611686018427387903",
        rest: "7",
        wrapped: "0 - 4611686018427387904",
        unsigned: false,
    },
];

/// Source, the declarations before `score`, the statements before the use, and the value.
/// `{T}` is the type and `{V}` the number.
const SOURCES: &[(&str, &str, &str, &str)] = &[
    ("let", "", "let v: {T} = {V};", "v"),
    (
        "inferred",
        "fn f() -> {T} { return {V}; }",
        "let v = f();",
        "v",
    ),
    ("const", "const K: {T} = {V};", "", "K"),
    ("param", "", "", "v"),
    (
        "field",
        "struct S { n: i64, a: {T} }",
        "let s = S { n: 1, a: {V} };",
        "s.a",
    ),
    ("element", "", "let a: array<{T}> = [{V}, 3];", "a[0]"),
    ("fixed", "", "let a: [{T}; 2] = [{V}, 3];", "a[0]"),
    (
        "payload",
        "fn f(x: i64) -> Option<{T}> { if x > 0 { return Some({V}); } return None; }",
        "",
        "f(1).unwrap()",
    ),
    (
        "fallback",
        "fn f(x: i64) -> Option<{T}> { if x > 0 { return Some({V}); } return None; }\nfn g() -> {T} { return {V}; }",
        "",
        "f(0).unwrap_or(g())",
    ),
    (
        "block",
        "fn f() -> {T} { return {V}; }",
        "let v = { let t: {T} = f(); t };",
        "v",
    ),
    (
        "if",
        "",
        "let u: {T} = {V}; let z: i64 = 1; let v = if z > 0 { u } else { 1 };",
        "v",
    ),
    (
        "match",
        "",
        "let u: {T} = {V}; let z: i64 = 1; let v = match z { 1 => u, _ => 2, };",
        "v",
    ),
    ("call", "fn f() -> {T} { return {V}; }", "", "f()"),
    ("import", "", "", "lib_a.f()"),
    (
        "method",
        "struct S { a: {T} }\nfn s_get(s: S) -> {T} { return s.a; }",
        "let s = S { a: {V} };",
        "s.get()",
    ),
    ("alias", "type W = {T};", "let v: W = {V};", "v"),
    (
        "tuple",
        "",
        "let t: ({T}, i64) = ({V}, 1); let (v, w) = t;",
        "v",
    ),
    (
        "generic",
        "fn id<T>(x: T) -> T { return x; }",
        "let u: {T} = {V};",
        "id(u)",
    ),
    (
        "shadow",
        "",
        "let v: u64 = 7; let s: i64 = { let v: {T} = {V}; 1 }; let v: {T} = {V};",
        "v",
    ),
];

/// Use, the number that `v` holds, and the condition that is true.
fn uses(ty: &Type) -> Vec<(&'static str, &'static str, String)> {
    let is = |text: &str, want: &str| format!("(({text}) as i64) == {want}");
    let less = if ty.unsigned {
        "({v}) > 5"
    } else {
        "({v}) < 5"
    };
    let float = if ty.unsigned {
        "(({v}) as f64) > 0.5"
    } else {
        "(({v}) as f64) < 0.5"
    };
    vec![
        ("compare", ty.minus, less.to_string()),
        ("divide", ty.top, is("({v}) / 2", ty.half)),
        ("remainder", ty.top, is("({v}) % 10", ty.rest)),
        ("shift", ty.top, is("({v}) >> 1", ty.half)),
        ("narrow", ty.top, is("(({v}) + 1) / 2", ty.wrapped)),
        ("float", ty.minus, float.to_string()),
    ]
}

fn run(chosen: &[&str]) {
    let mut rows = 0;
    for (source, before, body, value) in SOURCES.iter().filter(|s| chosen.contains(&s.0)) {
        for ty in TYPES {
            for (at, (_, number, condition)) in uses(ty).iter().enumerate() {
                let fill = |t: &str| t.replace("{T}", ty.name).replace("{V}", number);
                let (decl, stmts) = (fill(before), fill(body));
                let condition = condition.replace("{v}", value);
                let param = if *source == "param" {
                    format!("v: {}", ty.name)
                } else {
                    String::new()
                };
                let name = format!("use_{at}");
                let modules = format!("pub fn f() -> {} {{ return {number}; }}", ty.name);
                let given = if *source == "param" { *number } else { "" };
                let main = format!(
                    "import lib_a;\n{decl}\nfn {name}({param}) -> i64 {{ {stmts} if {condition} {{ return 1; }} return 0; }}\n\
                     fn score() -> i64 {{ return {name}({given}); }}"
                );
                let stem = format!("table_{source}_{}_{at}", ty.name);
                assert_both_true(&stem, &main, &[("lib_a", &modules)]);
                assert_native_equal_or_refused(&stem, &main, &[("lib_a", &modules)]);
                rows += 1;
            }
        }
    }
    assert_eq!(
        rows,
        chosen.len() * TYPES.len() * 6,
        "every source of the list ran"
    );
}

#[test]
fn bindings() {
    run(&["let", "inferred", "const", "param", "alias", "shadow"]);
}

#[test]
fn parts() {
    run(&["field", "element", "fixed", "payload", "fallback", "tuple"]);
}

#[test]
fn values() {
    run(&[
        "block", "if", "match", "call", "import", "method", "generic",
    ]);
}

/// The table can fail: a wrong number is seen in the executable.
#[test]
fn a_literal_row_is_the_control() {
    let main = "fn score() -> i64 { if 7 / 2 == 3 { return 1; } return 0; }";
    assert_build("table_control", main, &[], 1);
}
