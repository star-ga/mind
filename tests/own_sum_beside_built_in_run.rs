// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An imported enum named `Result` or `Option` beside the built-in one of a file. A name without
//! a type gets the enum of its first use with a type, and a value of the one enum never stands at
//! a place of the other one: such a program is refused.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test own_sum_beside_built_in_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both_true, assert_build, assert_refused};

const OTHER_NAME: &str = "pub enum Result { Fail(i64), Ok(i64) }
pub fn val(r: Result) -> i64 { match r { Result::Ok(v) => v, Result::Fail(e) => e + 100 } }
";
const LEVEL: &str = "pub enum Option { Low, None, High }
pub fn val(o: Option) -> i64 { match o { Option::None => 1, Option::Low => 2, Option::High => 3 } }
";
const FIND: &str = "pub fn find(n: i64) -> Option<i64> { if n > 0 { return Some(n) }
    return None }
";
const ERR_FIRST: &str = "pub enum Result { Err(i64), Ok(i64) }
pub struct Job { id: i64, end: Result }
pub fn val(r: Result) -> i64 { match r { Result::Ok(v) => v, Result::Err(e) => e + 100 } }
pub fn mk(n: i64) -> Result { if n > 0 { return Result::Ok(n) }
    return Result::Err(3) }
pub fn job(n: i64) -> Job { return Job { id: 1, end: mk(n) } }
";
const NONE_FIRST: &str = "pub enum Option { None, Some(i64) }
pub struct Cell { v: Option }
pub fn get(c: Cell) -> i64 { match c.v { Option::Some(v) => v, Option::None => 100 } }
pub fn val(r: Option) -> i64 { match r { Some(v) => v, None => 100 } }
pub fn mk(n: i64) -> Option { if n > 0 { return Some(n) }
    return None }
";
const PENDING: &str = "pub enum Result { Pending, Ok(i64), Err(i64) }
pub fn val(r: Result) -> i64 {
    match r { Result::Ok(v) => v, Result::Err(e) => e + 100, Result::Pending => 9 }
}
";
const TWO_PARTS: &str = "pub enum Result { Ok(i64, i64), Err(i64) }
pub fn val(r: Result) -> i64 { match r { Result::Ok(a, b) => a * 10 + b, Result::Err(e) => e + 100 } }
pub fn mk(n: i64) -> Result { if n > 0 { return Result::Ok(n, 3) }
    return Result::Err(9) }
";
const NO_PARTS: &str = "pub enum Result { Ok, Err }
pub fn val(r: Result) -> i64 { match r { Result::Ok => 1, Result::Err => 2 } }
";
const TEXT: &str = "pub enum Option { None, Some(String) }
pub fn val(o: Option) -> i64 { match o { Option::Some(s) => 1, Option::None => 2 } }
";

/// Rows for the build alone: the test runner is not asked for a bare
/// variant without parts.
const BUILD: [&str; 5] = [
    "beside_type_argument",
    "beside_type_no_parts",
    "beside_type_other_file",
    "beside_module_no_parts",
    "beside_module_text",
];

fn assert_row(stem: &str, main: &str, modules: &[(&str, &str)]) {
    if BUILD.contains(&stem) {
        assert_build(stem, main, modules, 1);
    } else {
        assert_both_true(stem, main, modules);
    }
}

#[test]
fn the_first_use_with_a_type_decides_for_a_name() {
    for (stem, main, module) in [
        (
            "argument",
            "use r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn a() -> i64 { let x = Ok(7);
    return val(x) }
fn score() -> i64 { if a() == 7 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "assigned",
            "use r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn a() -> i64 { let mut x = Ok(7);
    x = mk(0);
    return val(x) }
fn score() -> i64 { if a() == 103 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "element",
            "use r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn a(i: i64) -> i64 { let xs = [Ok(7), Err(2)];
    return val(xs[i]) }
fn score() -> i64 { if a(0) == 7 && a(1) == 102 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "result",
            "use r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn a(n: i64) -> Result { let x = Err(n);
    return x }
fn score() -> i64 { if val(a(4)) == 104 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "field",
            "use r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn a(n: i64) -> i64 { let x = Err(n);
    let j = Job { id: 1, end: x };
    return val(j.end) }
fn score() -> i64 { if a(4) == 104 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "branches",
            "use r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn a(n: i64) -> i64 { let x = if n > 0 { Ok(7) } else { mk(0) };
    return val(x) }
fn score() -> i64 { if a(1) == 7 && a(0) == 103 && q(10) == 5 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "alone",
            "use r;
fn a() -> i64 { let x = Ok(7);
    return val(x) }
fn score() -> i64 { if a() == 7 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "built_in",
            "use r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn b(r: Result<i64, i64>) -> i64 { match r { Ok(v) => v, Err(e) => e + 50 } }
fn a() -> i64 { let x = Err(7);
    return b(x) }
fn score() -> i64 { if a() == 57 && val(mk(0)) == 103 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
    ] {
        assert_row(&format!("beside_use_{stem}"), main, &[("r", module)]);
    }
}

#[test]
fn a_type_and_a_call_with_the_module_name() {
    for (stem, main, module) in [
        (
            "result_type",
            "use r;
fn go(n: i64) -> r.Option { if n > 2 { return None; }
    return Some(n); }
fn score() -> i64 { if val(go(7)) == 100 && val(go(1)) == 1 { return 1 }
    return 0 }",
            NONE_FIRST,
        ),
        (
            "argument",
            "use r;
fn score() -> i64 { if r.val(Err(4)) == 104 && r.val(Ok(5)) == 5 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "three",
            "use r;
fn score() -> i64 { if r.val(Err(4)) == 104 && r.val(Ok(5)) == 5 && r.val(Result::Pending) == 9 { return 1 }
    return 0 }",
            PENDING,
        ),
        (
            "two_parts",
            "use r;
fn score() -> i64 { if r.val(Ok(5, 6)) == 56 && r.val(Err(4)) == 104 { return 1 }
    return 0 }",
            TWO_PARTS,
        ),
        (
            "no_parts",
            "use r;
fn score() -> i64 { if r.val(Ok) == 1 && r.val(Err) == 2 { return 1 }
    return 0 }",
            NO_PARTS,
        ),
        (
            "text",
            "use r;
fn score() -> i64 { if r.val(Some(\"ab\")) == 1 && r.val(None) == 2 { return 1 }
    return 0 }",
            TEXT,
        ),
        (
            "binding",
            "use r;
fn a(n: i64) -> i64 { let x: r.Result = Err(n);
    return r.val(x) }
fn score() -> i64 { if a(4) == 104 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "field",
            "use r;
struct Own { e: r.Result }
fn a(o: Own) -> i64 { return r.val(o.e) }
fn score() -> i64 { if a(Own { e: Err(4) }) == 104 && a(Own { e: Ok(5) }) == 5 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "list",
            "use r;
fn a(i: i64) -> i64 { let xs: array<r.Result> = [Ok(5), Err(4)];
    return r.val(xs[i]) }
fn score() -> i64 { if a(0) == 5 && a(1) == 104 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "pattern",
            "use r;
fn a(n: i64) -> i64 { let x: r.Result = Ok(n);
    match x { r.Result::Ok(a) => a, r.Result::Err(e) => e + 100 } }
fn score() -> i64 { if a(5) == 5 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
    ] {
        assert_row(&format!("beside_module_{stem}"), main, &[("r", module)]);
    }
}

#[test]
fn the_type_of_the_place_decides_between_the_two() {
    for (stem, main, module) in [
        (
            "order",
            "use r;
fn here(n: i64) -> Result { if n > 0 { return Ok(n) }
    return Err(4) }
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn score() -> i64 { if val(here(7)) == 7 && val(here(0)) == 104 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "two_parts",
            "use r;
fn here(n: i64) -> Result { if n > 0 { return Ok(n, 3) }
    return Err(4) }
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn score() -> i64 { if val(here(7)) == 73 && val(here(0)) == 104 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            TWO_PARTS,
        ),
        (
            "no_parts",
            "use r;
fn here(n: i64) -> Result { if n > 0 { return Ok }
    return Err }
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn score() -> i64 { if val(here(7)) == 1 && val(here(0)) == 2 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            NO_PARTS,
        ),
        (
            "other_name",
            "use r;
fn here(n: i64) -> Result { return Ok(n) }
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn score() -> i64 { if val(here(7)) == 7 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            OTHER_NAME,
        ),
        (
            "argument",
            "use r;
fn first(v: array<i64>) -> Option<i64> { if v.len() > 0 { return Some(v[0]) }
    return None }
fn q(n: i64) -> i64 { match first([n]) { Some(v) => v, None => 50 } }
fn score() -> i64 { if val(None) == 1 && q(8) == 8 { return 1 }
    return 0 }",
            LEVEL,
        ),
        (
            "pattern",
            "use r;
fn h(x: Result) -> i64 { match x { Ok(v) => v, Err(e) => e + 70 } }
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn score() -> i64 { if h(mk(5)) == 5 && h(mk(0)) == 73 && q(10) == 5 && q(3) == 53 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "other_file",
            "use r;
use u;
fn q(n: i64) -> i64 { match find(n) { Some(v) => v, None => 50 } }
fn score() -> i64 { if val(Some(6)) == 6 && val(None) == 100 && q(8) == 8 && q(0) == 50 { return 1 }
    return 0 }",
            NONE_FIRST,
        ),
    ] {
        let modules = [("r", module), ("u", FIND)];
        assert_row(&format!("beside_type_{stem}"), main, &modules);
    }
}

#[test]
fn a_value_of_the_other_enum_is_refused() {
    for (stem, main) in [
        (
            "call",
            "use r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn score() -> i64 { return val(half(10)) }",
        ),
        (
            "back",
            "use r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn b(r: Result<i64, i64>) -> i64 { match r { Ok(v) => v, Err(e) => e + 50 } }
fn score() -> i64 { return b(mk(0)) + q(10) }",
        ),
        (
            "both_uses",
            "use r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
fn q(n: i64) -> i64 { match half(n) { Ok(v) => v, Err(e) => e + 50 } }
fn b(r: Result<i64, i64>) -> i64 { match r { Ok(v) => v, Err(e) => e + 50 } }
fn score() -> i64 { let x = Err(7);
    return val(x) + b(x) + q(10) }",
        ),
    ] {
        let stem = format!("beside_other_{stem}");
        assert_refused(&stem, main, &[("r", ERR_FIRST)], &["the enum of that name"]);
    }
}
