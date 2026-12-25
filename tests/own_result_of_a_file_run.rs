// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An enum named `Result` or `Option` that another file declares: a file that imports it uses its
//! variants, and the built-in one stays beside it.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test own_result_of_a_file_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, check};

const MODEL: &str = "pub enum Result { Pass, Fail }
pub fn val(r: Result) -> i64 { match r { Result::Pass => 5, Result::Fail => 6 } }
pub fn mk(n: i64) -> Result { if n == 0 { return Result::Fail }\n    return Result::Pass }
pub enum Colour { Red, Green }
pub fn col(c: Colour) -> i64 { match c { Colour::Red => 1, Colour::Green => 2 } }
";
const FOUND: &str = "pub enum Option { Yes(i64), No }
pub fn mk(n: i64) -> Option { if n == 0 { return Option::No }\n    return Option::Yes(n) }
";

fn main_of(module: &str, body: &str) -> String {
    format!("import {module};\nfn score() -> i64 {{\n    {body}\n}}")
}

#[test]
fn the_variants_of_the_other_file_are_known() {
    for (stem, body, expected) in [
        (
            "values",
            "return model.val(model.Result::Pass) + model.val(model.Result::Fail)",
            11,
        ),
        (
            "typed",
            "let r: model.Result = model.Result::Pass\n    return model.val(r)",
            5,
        ),
        (
            "qualified_arms",
            "match model.mk(0) { model.Result::Pass => 5, model.Result::Fail => 6, }",
            6,
        ),
        (
            "bare_arms",
            "let r: Result = mk(0)\n    match r { Result::Pass => 5, Result::Fail => 6, }",
            6,
        ),
    ] {
        let main = main_of("model", body);
        assert_both(&format!("own_{stem}"), &main, &[("model", MODEL)], expected);
    }
    let main = main_of(
        "found",
        "match found.mk(4) { found.Option::Yes(x) => x, found.Option::No => 6, }",
    );
    assert_both("own_payload", &main, &[("found", FOUND)], 4);
}

#[test]
fn a_missing_arm_and_an_unknown_variant_are_refused() {
    for (stem, body, words) in [
        (
            "missing",
            "match model.mk(0) { model.Result::Pass => 5, }",
            "Result::Fail`",
        ),
        (
            "unknown",
            "return model.val(model.Result::Pas)",
            "unknown variant `Pas` of",
        ),
        (
            "unknown_of_another_enum",
            "return model.col(model.Colour::Gren)",
            "unknown variant `Gren` of",
        ),
    ] {
        let (rc, log) = check(
            &format!("own_{stem}"),
            &main_of("model", body),
            &[("model", MODEL)],
        );
        assert_ne!(rc, 0, "{stem}: {log}");
        assert!(log.contains(words), "{stem}: {log}");
        assert!(!log.contains("`Result::Err`"), "{stem}: {log}");
    }
}

/// The enum of the other file has the variants of the built-in one, but no values.
const PLAIN: &str = "pub enum Result { Ok, Err }
pub struct Job { id: i64, end: Result }
pub fn val(r: Result) -> i64 { match r { Result::Ok => 1, Result::Err => 2 } }
pub fn of(j: Job) -> i64 { return val(j.end) }
pub fn run(n: i64) -> Result { if n > 0 { return Result::Ok }\n    return Result::Err }
";

#[test]
fn an_enum_with_the_variants_of_the_built_in_one_keeps_its_numbers() {
    for (stem, body, expected) in [
        (
            "values",
            "return r.val(r.Result::Ok) * 10 + r.val(r.Result::Err)",
            12,
        ),
        (
            "name",
            "let x: r.Result = r.Result::Err\n    return r.val(x)",
            2,
        ),
        (
            "field",
            "return r.of(r.Job { id: 4, end: r.Result::Err })",
            2,
        ),
        (
            "arms",
            "match r.run(1) { r.Result::Ok => 1, r.Result::Err => 2, }",
            1,
        ),
    ] {
        assert_both(
            &format!("plain_{stem}"),
            &main_of("r", body),
            &[("r", PLAIN)],
            expected,
        );
    }
}

#[test]
fn the_built_in_one_works_beside_the_one_of_another_file() {
    let main = "import r;
fn k(n: i64) -> Result<i64, i64> { if n > 0 { return Ok(n) }\n    return Err(0 - n) }
fn score() -> i64 { match k(3) { Ok(v) => v + r.val(r.run(0)), Err(e) => e, } }";
    assert_both("plain_beside", main, &[("r", PLAIN)], 5);
}

#[test]
fn a_variant_without_a_value_beside_ok_and_err_has_its_box() {
    for (stem, name, ok, err) in [
        ("result", "Result", "Ok", "Err"),
        ("option", "Option", "Some", "Bad"),
    ] {
        let own = format!(
            "pub enum {name} {{ {ok}(i64), {err}(i64), Pending }}
pub fn run(n: i64) -> {name} {{
    if n == 1 {{ return {name}::{ok}(7) }}
    if n == 2 {{ return {name}::Pending }}
    return {name}::{err}(3)
}}
pub fn val(r: {name}) -> i64 {{
    match r {{ {name}::{ok}(n) => n, {name}::{err}(e) => e + 100, {name}::Pending => 5 }}
}}
"
        );
        let body = "fn score() -> i64 { if val(run(1)) * 1000 + val(run(2)) * 100 + val(run(3)) == 7603 { return 1 }\n    return 0 }";
        let one = format!("{}{body}", own.replace("pub ", ""));
        assert_both(&format!("third_{stem}"), &one, &[], 1);
        let two = format!("import r;\n{}", body.replace("val(run", "r.val(r.run"));
        assert_both(&format!("third_{stem}_file"), &two, &[("r", &own)], 1);
    }
}

/// The first variant is the one that the built-in `Option` has without a value too.
const LEVEL: &str = "pub enum Option { None, Low, High }
pub fn run(n: i64) -> Option {
    if n == 1 { return Option::Low }
    if n == 2 { return Option::High }
    return Option::None
}
pub fn val(o: Option) -> i64 { match o { Option::None => 1, Option::Low => 2, Option::High => 3 } }
";

#[test]
fn a_none_with_the_name_of_its_enum_is_the_one_of_the_file() {
    for (stem, body, expected) in [
        ("none", "match r.run(0) { r.Option::None => 1, _ => 2 }", 1),
        ("other", "match r.run(1) { r.Option::None => 1, _ => 2 }", 2),
        ("argument", "return r.val(r.Option::None)", 1),
        (
            "name",
            "let x: r.Option = r.Option::None\n    return r.val(x)",
            1,
        ),
        (
            "equal",
            "if r.run(0) == r.Option::None { return 1 }\n    return 0",
            1,
        ),
    ] {
        assert_both(
            &format!("level_{stem}"),
            &main_of("r", body),
            &[("r", LEVEL)],
            expected,
        );
    }
}

#[test]
fn a_bare_none_is_the_built_in_one() {
    let find =
        "pub fn find(n: i64) -> Option<i64> { if n > 0 { return Some(n) }\n    return None }";
    let main = "import r;\nimport u;\nfn score() -> i64 {
    if u.find(0) == None { return r.val(r.run(2)) }\n    return 9\n}";
    assert_both("level_bare", main, &[("r", LEVEL), ("u", find)], 3);
    let main = "import r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }\n    return Err(n) }
fn score() -> i64 {
    let a = match half(10) { Ok(n) => n, Err(e) => e }\n    return a + r.val(r.run(1))\n}";
    assert_both("plain_values", main, &[("r", PLAIN)], 6);
}

#[test]
fn both_enums_of_one_name_work_in_one_file() {
    let first = "import r;
fn first(v: array<i64>) -> Option<i64> { if v.len() > 0 { return Some(v[0]) }\n    return None }
fn score() -> i64 {
    let a = match first([8]) { Some(x) => x, None => 0 }\n    ";
    for (stem, last, expected) in [
        ("value", "return a * 10 + r.val(r.Option::None)", 81),
        (
            "arm",
            "let b = match r.run(1) { r.Option::Low => 5, _ => 6 }\n    return a * 10 + b",
            85,
        ),
    ] {
        let main = format!("{first}{last}\n}}");
        assert_both(
            &format!("both_option_{stem}"),
            &main,
            &[("r", LEVEL)],
            expected,
        );
    }
    let main = "import r;
fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }\n    return Err(n) }
fn score() -> i64 {
    let a = match half(10) { Ok(n) => n, Err(e) => e }
    let b = match r.run(1) { r.Result::Ok => 1, r.Result::Err => 2 }
    return a * 10 + b\n}";
    assert_both("both_result", main, &[("r", PLAIN)], 51);
}

/// Each of two files has an enum of one name, public or private, and matches its own.
#[test]
fn a_file_matches_its_own_enum_beside_one_of_an_import() {
    for (stem, word) in [("pub", "pub enum"), ("own", "enum")] {
        let far = format!("{word} E {{ P(u8), R }}\npub fn z() -> i64 {{ return 0 }}");
        let near = "import far;
pub enum E { P(i64), Q }
pub fn run() -> i64 {
    let e = E::P(300)
    return match e { E::P(x) => x - 258 + far.z(), E::Q => 0, }
}";
        let main = "import near;\nfn score() -> i64 { return near.run() }";
        let modules = [("far", far.as_str()), ("near", near)];
        assert_both(&format!("two_enums_{stem}"), main, &modules, 42);
    }
}
