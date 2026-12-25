// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Forms where a line end, one glued mark or two names made another program than the written
//! one:
//!
//! * `return` at the end of its line gave no value, and the value on the next line never ran;
//! * `pub` in front of a statement inside a function was dropped;
//! * `1./4.0` was the element-wise `./` of an integer and a float and failed in the back end;
//! * `invariant a_b { c }` and `invariant a { b_c }` got one link name.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test parser_line_forms_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

use libmind::parser::parse_with_diagnostics;

const T: &str = "parser_line_forms_run";

/// Is the text refused with a message that holds `part`?
fn refused(src: &str, part: &str) {
    let found = parse_with_diagnostics(src).expect_err(src);
    assert!(
        found.iter().any(|d| d.message.contains(part)),
        "{src}: {found:?}"
    );
}

/// The exit status of the executable is `want`, and `mindc check` accepts the text.
fn gives(stem: &str, src: &str, want: i32) {
    let (code, said) = legs::check(T, stem, src);
    assert_eq!(code, 0, "{stem}: {said}");
    if let Some(got) = legs::mlir_exit(T, stem, src) {
        assert_eq!(got, want, "{stem}");
    }
}

#[test]
fn the_value_of_a_return_stands_on_the_next_line() {
    let src = "fn r(a: i64, b: i64) -> i64 {\n    return\n        a + b\n}\n\
               pub fn main() -> i64 { return r(2, 3); }\n";
    gives("return_below", src, 5);
    let (code, said) = legs::eval_test(
        T,
        "return_below_test",
        "fn r(a: i64) -> i64 {\n    return\n        -a\n}\n\
         #[test]\nfn t() { assert r(-7) == 7; }\n",
    );
    assert_eq!(code, 0, "{said}");
}

/// Without a result the next line is a statement of its own, and a `return` that ends its block
/// stays as it was.
#[test]
fn a_return_without_a_value_stays() {
    let src = "fn stop(z: i64) {\n    if z > 0 {\n        return\n    }\n    return;\n}\n\
               fn one(z: i64) -> i64 {\n    stop(z)\n    return 9\n}\n\
               pub fn main() -> i64 { return one(1); }\n";
    gives("return_bare", src, 9);
}

#[test]
fn pub_in_front_of_a_statement_changes_nothing() {
    for (i, (body, want)) in [
        ("pub let x: i64 = 4\n    x", 4),
        ("let mut x = 1\n    pub x = 5\n    x", 5),
        ("pub print(1)\n    0", 0),
        ("pub return 7", 7),
        ("if 1 > 0 { pub let y = 2; }\n    3", 3),
        ("for i in 0..2 { pub break }\n    6", 6),
    ]
    .into_iter()
    .enumerate()
    {
        let src = format!("pub fn main() -> i64 {{\n    {body}\n}}\n");
        gives(&format!("pub_statement_{i}"), &src, want);
    }
    let src = "fn f() -> i64 {\n    pub let b: i64 = 2;\n    b\n}\n\
               #[test]\nfn t() { assert f() == 2; }\n";
    let (code, said) = legs::eval_test(T, "pub_let_test", src);
    assert_eq!(code, 0, "{said}");
    let src = "module m {\n    pub fn two() -> i64 { 2 }\n}\npub const k: i64 = 3\n\
               pub const C: i64 = 4\npub struct S { pub a: i64 }\n\
               pub fn main() -> i64 { let s = S { a: C }; return s.a + two() + k; }\n";
    gives("pub_items", src, 9);
}

#[test]
fn a_whole_number_with_a_glued_point_is_a_float_beside_a_float() {
    let src = "pub fn main() -> i64 {\n    let z: f64 = 1.e3;\n    0\n}\n";
    refused(src, "no float");
    for (i, (value, want)) in [
        ("1./4.0", "0.25"),
        ("2.*3.0", "6.0"),
        ("2.+3.0", "5.0"),
        ("9.-2.0", "7.0"),
        ("1./ 4e0", "0.25"),
    ]
    .into_iter()
    .enumerate()
    {
        let src = format!(
            "fn f() -> i64 {{\n    let z: f64 = {value};\n    if z == {want} {{ return 5; }}\n    \
             0\n}}\n#[test]\nfn t() {{ assert f() == 5; }}\n\
             pub fn main() -> i64 {{ return f(); }}\n"
        );
        gives(&format!("glued_float_{i}"), &src, 5);
        let (code, said) = legs::eval_test(T, &format!("glued_float_test_{i}"), &src);
        assert_eq!(code, 0, "{value}: {said}");
    }
    let src = "pub fn main() -> i64 {\n    let z: f64 = 1.0 / 4.0;\n    let mut s: i64 = 0;\n    \
               for i in 1..4 { s = s + i; }\n    if z == 0.25 { return s; }\n    0\n}\n";
    gives("float_digit", src, 6);
}

/// Between two integers the glued operator is the element-wise one.
#[test]
fn a_point_glued_to_an_operator_of_two_integers() {
    let src = "pub fn main() -> i64 {\n    let a: i64 = 6;\n    \
               return 6./2 * 10 + 2.*3 * 10 + 12./a;\n}\n";
    gives("glued_integers", src, 92);
}

/// Two invariant blocks whose block and predicate join to one name keep two functions.
#[test]
fn two_predicates_with_one_joined_name() {
    let src = "invariant a_b { c(x: i64): i64 { 1 } }\ninvariant a { b_c(x: i64): i64 { 2 } }\n\
               pub fn main() -> i64 { return a_b.c(0) * 10 + a.b_c(0); }\n";
    gives("joined_names", src, 12);
    let src = "invariant a_b { c(x: i64): i64 { x + 1 } }\n\
               pub fn main() -> i64 { return a_b.c(3) + a_b_c(4); }\n";
    gives("one_name", src, 9);
}

/// The formatter keeps the point beside the operator: `1 ./ 4.0` would be an integer and a float.
#[test]
fn the_formatter_keeps_the_point_of_such_a_float() {
    let src = "fn f() -> i64 {\n    let a: f64 = 2.0;\n    \
               let z: f64 = a * 2.*3.0 + 9.-2.0 + 2.+3.0 + -1./ 4e0;\n    \
               if z == 23.75 { return 5; }\n    0\n}\n\
               pub fn main() -> i64 { return f(); }\n";
    // The printer of the library: `mindc fmt` runs the built image of the MIND formatter.
    let format = |text: &str| libmind::fmt::format_source(text, &Default::default());
    let out = format(src).expect("formatted");
    let want = "a * 2.* 3.0 + 9.- 2.0 + 2.+ 3.0 + -1./ 4e0;";
    assert!(out.contains(want), "{out}");
    assert_eq!(format(&out).expect("formatted again"), out);
    gives("glued_float_fmt_run", &out, 5);
}
