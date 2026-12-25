// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare `Ok`, `Err`, `Some` or `None` in a file that imports an enum named `Result` or `Option`
//! is a variant of that enum, as a value and as a pattern, whatever the order and the number of
//! parts of its variants.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test own_sum_of_an_import_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_both_true, assert_build, assert_refused};

const ERR_FIRST: &str = "pub enum Result { Err(i64), Ok(i64) }
pub struct Job { id: i64, end: Result }
pub fn val(r: Result) -> i64 { match r { Result::Ok(v) => v, Result::Err(e) => e + 100 } }
pub fn mk(n: i64) -> Result { if n > 0 { return Result::Ok(n) }
    return Result::Err(3) }
pub fn job(n: i64) -> Job { return Job { id: 1, end: mk(n) } }
";
const OK_FIRST: &str = "pub enum Result { Ok(i64), Err(i64) }
pub fn val(r: Result) -> i64 { match r { Ok(v) => v, Err(e) => e + 100 } }
";
const NONE_FIRST: &str = "pub enum Option { None, Some(i64) }
pub struct Cell { v: Option }
pub fn get(c: Cell) -> i64 { match c.v { Option::Some(v) => v, Option::None => 100 } }
pub fn val(r: Option) -> i64 { match r { Some(v) => v, None => 100 } }
pub fn mk(n: i64) -> Option { if n > 0 { return Some(n) }
    return None }
";
const TWO_PARTS: &str = "pub enum Result { Ok(i64, i64), Err(i64) }
pub fn val(r: Result) -> i64 { match r { Result::Ok(a, b) => a * 10 + b, Result::Err(e) => e + 100 } }
pub fn mk(n: i64) -> Result { if n > 0 { return Result::Ok(n, 3) }
    return Result::Err(9) }
";
const LEVEL: &str = "pub enum Option { Low, None, High }
pub fn val(o: Option) -> i64 { match o { Option::None => 1, Option::Low => 2, Option::High => 3 } }
";
const NO_PARTS: &str = "pub enum Result { Ok, Err }
pub fn val(r: Result) -> i64 { match r { Result::Ok => 1, Result::Err => 2 } }
";
const BUSY: &str = "pub enum Result { Ok(i64), Err(String), Busy }
pub fn val(r: Result) -> i64 {
    match r { Result::Ok(v) => v, Result::Err(e) => { let t: String = e; t.len() + 100 }, Result::Busy => 9 }
}
";
const TEXT: &str = "pub enum Result { Ok(i64), Err(String) }
pub fn mk(n: i64) -> Result { if n > 0 { return Result::Ok(n) }
    return Result::Err(\"four\") }
";
const FLOAT: &str = "pub enum Option { Some(f64), None }
pub fn mk(n: i64) -> Option { if n > 0 { return Option::Some(2.5) }
    return Option::None }
";
const BYTE: &str = "pub enum Option { Some(u8), None }
pub fn mk(n: i64) -> Option { if n > 0 { return Option::Some(200) }
    return Option::None }
";
const FAIL: &str = "pub enum Result { Fail(i64), Ok(i64) }
pub fn val(r: Result) -> i64 { match r { Result::Ok(v) => v, Result::Fail(e) => e + 100 } }
";

/// Rows for the build alone: the test runner has no `u8` and no `f64` payload of its width, and it
/// is not asked for a variant without parts.
const BUILD: [&str; 6] = [
    "sum_value_argument",
    "sum_value_no_parts",
    "sum_value_field",
    "sum_pattern_float",
    "sum_pattern_byte",
    "sum_third_byte",
];

fn assert_row(stem: &str, main: &str, modules: &[(&str, &str)]) {
    if BUILD.contains(&stem) {
        assert_build(stem, main, modules, 1);
    } else {
        assert_both_true(stem, main, modules);
    }
}

#[test]
fn a_bare_value_is_the_variant_of_the_imported_enum() {
    for (stem, main, module) in [
        (
            "result",
            "use r;
fn here(n: i64) -> Result { if n > 0 { return Ok(n) }
    return Err(4) }
fn score() -> i64 { if val(here(7)) == 7 && val(here(0)) == 104 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "same_order",
            "use r;
fn here(n: i64) -> Result { if n > 0 { return Ok(n) }
    return Err(4) }
fn score() -> i64 { if val(here(7)) == 7 && val(here(0)) == 104 { return 1 }
    return 0 }",
            OK_FIRST,
        ),
        (
            "option",
            "use r;
fn here(n: i64) -> Option { if n > 0 { return Some(n) }
    return None }
fn score() -> i64 { if val(here(7)) == 7 && val(here(0)) == 100 { return 1 }
    return 0 }",
            NONE_FIRST,
        ),
        (
            "two_parts",
            "use r;
fn here(n: i64) -> Result { if n > 0 { return Ok(n, 3) }
    return Err(4) }
fn score() -> i64 { if val(here(7)) == 73 && val(here(0)) == 104 { return 1 }
    return 0 }",
            TWO_PARTS,
        ),
        (
            "argument",
            "use r;
fn score() -> i64 { if val(None) == 1 && val(Option::High) == 3 { return 1 }
    return 0 }",
            LEVEL,
        ),
        (
            "no_parts",
            "use r;
fn here(n: i64) -> Result { if n > 0 { return Ok }
    return Err }
fn score() -> i64 { if val(here(7)) == 1 && val(here(0)) == 2 { return 1 }
    return 0 }",
            NO_PARTS,
        ),
        (
            "field",
            "use r;
fn score() -> i64 { if get(Cell { v: Some(5) }) == 5 && val(Some(6)) == 6 && val(None) == 100 { return 1 }
    return 0 }",
            NONE_FIRST,
        ),
        (
            "third",
            "use r;
fn here(n: i64) -> Result { if n > 0 { return Ok(n) }
    if n < 0 { return Result::Busy }
    return Err(\"four\") }
fn score() -> i64 { if val(here(7)) == 7 && val(here(0)) == 104 && val(here(-1)) == 9 { return 1 }
    return 0 }",
            BUSY,
        ),
        (
            "written",
            "use r;
fn here(n: i64) -> Result { if n > 0 { return Result::Ok(n) }
    return Result::Err(4) }
fn score() -> i64 { if val(here(7)) == 7 && val(here(0)) == 104 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "no_name",
            "use r;
fn score() -> i64 { if val(mk(5)) == 5 && val(mk(0)) == 100 { return 1 }
    return 0 }",
            NONE_FIRST,
        ),
    ] {
        assert_row(&format!("sum_value_{stem}"), main, &[("r", module)]);
    }
}

#[test]
fn a_bare_pattern_is_the_variant_of_the_imported_enum() {
    for (stem, main, module) in [
        (
            "parameter",
            "use r;
fn h(x: Result) -> i64 { match x { Ok(v) => v, Err(e) => e + 70 } }
fn score() -> i64 { if h(mk(5)) == 5 && h(mk(0)) == 73 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "own_field",
            "use r;
fn k(n: i64) -> i64 { let j = job(n)
    match j.end { Ok(v) => v, Err(e) => e + 80 } }
struct Own { e: Result }
fn m(o: Own) -> i64 { match o.e { Ok(v) => v, Err(e) => e + 90 } }
fn score() -> i64 { if k(6) == 6 && k(0) == 83 && m(Own { e: mk(4) }) == 4 && m(Own { e: mk(0) }) == 93 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "name",
            "use r;
fn g(n: i64) -> i64 { let x: Result = mk(n)
    match x { Ok(v) => v, Err(e) => e + 60 } }
fn w(n: i64) -> i64 { let x: r.Result = mk(n)
    match x { Ok(v) => v, _ => 61 } }
fn score() -> i64 { if g(5) == 5 && g(0) == 63 && w(5) == 5 && w(0) == 61 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "element",
            "use r;
fn l() -> i64 { let xs: array<Result> = [mk(1), mk(0), mk(2)]
    let mut t: i64 = 0
    for x in xs { match x { Ok(v) => { t = t * 100 + v }, Err(e) => { t = t * 100 + e + 40 } } }
    return t }
fn score() -> i64 { if l() == 14302 { return 1 }
    return 0 }",
            ERR_FIRST,
        ),
        (
            "text",
            "use r;
fn h(x: Result) -> i64 { match x { Ok(v) => v, Err(e) => { let t: String = e; t.len() + 70 } } }
fn score() -> i64 { if h(mk(5)) == 5 && h(mk(0)) == 74 { return 1 }
    return 0 }",
            TEXT,
        ),
        (
            "float",
            "use r;
fn h(x: Option) -> f64 { match x { Some(v) => v * 2.0, None => 1.0 } }
fn score() -> i64 { if h(mk(5)) == 5.0 && h(mk(0)) == 1.0 { return 1 }
    return 0 }",
            FLOAT,
        ),
        (
            "byte",
            "use r;
fn h(x: Option) -> i64 {
    match x { Some(v) => { let w = v + 100; return w as i64 }, None => { return 1 } }
}
fn score() -> i64 { if h(mk(5)) == 44 && h(mk(0)) == 1 { return 1 }
    return 0 }",
            BYTE,
        ),
        (
            "parts",
            "use r;
fn h(x: Result) -> i64 { match x { Ok(a, b) => a * 10 + b, Err(e) => e } }
fn score() -> i64 { if h(mk(5)) == 53 && h(mk(0)) == 9 { return 1 }
    return 0 }",
            TWO_PARTS,
        ),
    ] {
        assert_row(&format!("sum_pattern_{stem}"), main, &[("r", module)]);
    }
}

#[test]
fn an_enum_of_that_name_in_a_third_file_changes_nothing() {
    for (stem, main, module, name) in [
        (
            "parameter",
            "use r;
fn h(x: Result) -> i64 { match x { Ok(v) => v, Err(e) => e + 70 } }
fn score() -> i64 { if h(mk(5)) == 5 && h(mk(0)) == 73 { return 1 }
    return 0 }",
            ERR_FIRST,
            "Result",
        ),
        (
            "text",
            "use r;
fn h(x: Result) -> i64 { match x { Ok(v) => v, Err(e) => { let t: String = e; t.len() + 70 } } }
fn score() -> i64 { if h(mk(5)) == 5 && h(mk(0)) == 74 { return 1 }
    return 0 }",
            TEXT,
            "Result",
        ),
        (
            "byte",
            "use r;
fn h(x: Option) -> i64 {
    match x { Some(v) => { let w = v + 100; return w as i64 }, None => { return 1 } }
}
fn score() -> i64 { if h(mk(5)) == 44 && h(mk(0)) == 1 { return 1 }
    return 0 }",
            BYTE,
            "Option",
        ),
        (
            "parts",
            "use r;
fn h(x: Result) -> i64 { match x { Ok(a, b) => a * 10 + b, Err(e) => e } }
fn score() -> i64 { if h(mk(5)) == 53 && h(mk(0)) == 9 { return 1 }
    return 0 }",
            TWO_PARTS,
            "Result",
        ),
    ] {
        let module = format!("use s;\n{module}");
        let other = format!("pub enum {name} {{ Yes, No }}\npub fn one() -> i64 {{ return 1 }}\n");
        let modules = [("r", module.as_str()), ("s", other.as_str())];
        assert_row(&format!("sum_third_{stem}"), main, &modules);
    }
}

#[test]
fn an_import_of_the_enum_by_its_name_gives_its_variants() {
    for (stem, value) in [("written", "Result::Ok(4)"), ("bare", "Ok(4)")] {
        let main = format!(
            "use r.Result;\nuse r.val;
fn score() -> i64 {{ let x: Result = {value};\n    return val(x) + 1 }}"
        );
        assert_both(&format!("sum_named_{stem}"), &main, &[("r", ERR_FIRST)], 5);
    }
}

#[test]
fn a_bare_name_of_two_imported_enums_is_refused() {
    let main = "use r;\nuse s;\nfn score() -> i64 { let x = Ok(4);\n    return r.val(x) }";
    let modules = [("r", ERR_FIRST), ("s", FAIL)];
    assert_refused("sum_of_two", main, &modules, &["error["]);
}
