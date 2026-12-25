// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `?` on a call or a constant of another module: the early return gives the error of that call,
//! and the function runs one time, in the build and in `mindc test`.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test
//!        try_imported_call_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_both;

const A: (&str, &str) = (
    "a",
    "pub fn half(n: i64) -> Result<i64, i64> {\n\
     \x20   if n % 2 == 1 { return Err(40) }\n\
     \x20   return Ok(n / 2)\n}\n\
     pub fn zero(n: i64) -> Result<i64, i64> {\n\
     \x20   if n < 0 { return Err(0) }\n\
     \x20   return Ok(n)\n}\n\
     pub fn sub(n: i64, k: i64) -> Result<i64, i64> {\n\
     \x20   if n < k { return Err(k) }\n\
     \x20   return Ok(n - k)\n}\n\
     pub fn some(n: i64) -> Option<i64> {\n\
     \x20   if n < 0 { return None }\n\
     \x20   return Some(n)\n}\n",
);

fn program(head: &str, body: &str, call: &str) -> String {
    format!(
        "{head}\nfn go(n: i64) -> Result<i64, i64> {{\n    {body}\n}}\n\
         fn score() -> i64 {{ return match {call} {{ Ok(v) => 100 + v, Err(e) => e }}; }}\n"
    )
}

#[test]
fn the_error_of_an_imported_call_is_given_back() {
    let half = "let v = a.half(n)?\n    return Ok(v)";
    assert_both("odd", &program("import a;", half, "go(3)"), &[A], 40);
    assert_both("even", &program("import a;", half, "go(8)"), &[A], 104);
    let named = "let v = m.half(n)?\n    return Ok(v)";
    assert_both(
        "alias",
        &program("import a as m;", named, "go(3)"),
        &[A],
        40,
    );
    let zero = "let v = a.zero(n)?\n    return Ok(v)";
    assert_both("zero", &program("import a;", zero, "go(0 - 5)"), &[A], 0);
    let two = "return Ok(a.sub(n, 7)? + a.sub(n, 1)?)";
    assert_both("two_left", &program("import a;", two, "go(3)"), &[A], 7);
    assert_both("two_right", &program("import a;", two, "go(9)"), &[A], 110);
}

#[test]
fn a_missing_value_of_an_imported_call_is_given_back() {
    let main = |n: &str| {
        format!(
            "import a;\nfn go(n: i64) -> Option<i64> {{\n    let v = a.some(n)?\n    \
             return Some(v + 1)\n}}\n\
             fn score() -> i64 {{ return match go({n}) {{ Some(v) => v, None => 77 }}; }}\n"
        )
    };
    assert_both("none", &main("0 - 1"), &[A], 77);
    assert_both("some", &main("4"), &[A], 5);
}
