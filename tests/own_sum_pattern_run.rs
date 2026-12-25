// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `match` on a value of an imported enum named `Result` or `Option` whose variants are not the
//! ones of the built-in enum: other parts, another order, one variant more. The patterns are the
//! ones of the imported enum, bare and with its name. A pattern that the built-in enum does not
//! have stays refused on a value of the built-in one.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test own_sum_pattern_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused};

const TWO: &str = "pub enum Result { Ok(i64, i64), Err(i64) }
pub fn mk(n: i64) -> Result { if n > 0 { return Result::Ok(n, 3) }
    return Result::Err(9) }
";
const LEVEL: &str = "pub enum Option { Low, None, High }
pub fn level(n: i64) -> Option { if n > 1 { return Option::High }
    if n > 0 { return Option::Low }
    return Option::None }
";
const THREE: &str = "pub enum Result { Pending, Ok(i64), Err(i64) }
pub fn mk(n: i64) -> Result { if n > 0 { return Result::Ok(n) }
    if n < 0 { return Result::Pending }
    return Result::Err(4) }
";
const HALF: &str = "fn half(n: i64) -> Result<i64, i64> { if n % 2 == 0 { return Ok(n / 2) }
    return Err(n) }
";

#[test]
fn the_patterns_are_the_ones_of_the_imported_enum() {
    let sum = "fn score() -> i64 { return h(mk(5)) + h(mk(0)) }";
    let three = "fn score() -> i64 { return h(mk(10)) + h(mk(0)) + h(mk(-1)) }";
    let level = "fn score() -> i64 { return h(level(1)) * 100 + h(level(0)) * 10 + h(level(2)) }";
    for (stem, head, score, module, value) in [
        (
            "bare",
            "fn h(x: Result) -> i64 { match x { Ok(a, b) => a * 10 + b, Err(e) => e } }",
            sum,
            TWO,
            62,
        ),
        (
            "written",
            "fn h(x: Result) -> i64 { match x { Result::Ok(a, b) => a * 10 + b, Result::Err(e) => e } }",
            sum,
            TWO,
            62,
        ),
        (
            "one_more",
            "fn h(x: Result) -> i64 { match x { Ok(a) => a, Err(e) => e + 50, Result::Pending => 100 } }",
            three,
            THREE,
            164,
        ),
        (
            "rest",
            "fn h(x: Result) -> i64 { match x { Ok(a) => a, _ => 50 } }",
            three,
            THREE,
            110,
        ),
        (
            "without_parts",
            "fn h(x: Option) -> i64 { match x { Option::Low => 1, Option::None => 2, Option::High => 3 } }",
            level,
            LEVEL,
            123,
        ),
        (
            "bare_none",
            "fn h(x: Option) -> i64 { match x { Option::Low => 1, None => 2, Option::High => 3 } }",
            level,
            LEVEL,
            123,
        ),
    ] {
        let main = format!("use r;\n{head}\n{score}\n");
        assert_both(
            &format!("own_pattern_{stem}"),
            &main,
            &[("r", module)],
            value,
        );
    }
}

/// The type of the matched value selects the enum in a file that writes the built-in one too. The
/// words `Result<..>` in a text or a comment write no type.
#[test]
fn both_enums_of_one_name_have_their_own_number_of_parts() {
    const PAIR: &str = "pub enum Option { None, Some(i64, i64) }
pub fn mk(n: i64) -> Option { if n > 0 { return Option::Some(n, 3) }
    return Option::None }
";
    let own = "Ok(x, y) => x * 10 + y, Err(e) => e";
    let built_in = "match half(6) { Ok(x) => x, Err(e) => e + 40 }";
    for (stem, main, module, value) in [
        (
            "called",
            format!(
                "use r;\n{HALF}fn score() -> i64 {{ let a: i64 = match r.mk(5) {{ {own} }};\n    \
                 let b: i64 = {built_in};\n    return a + b }}\n"
            ),
            TWO,
            56,
        ),
        (
            "parameter",
            format!(
                "use r;\n{HALF}fn h(q: r.Result) -> i64 {{ return match q {{ {own} }} }}\n\
                 fn score() -> i64 {{ let b: i64 = {built_in};\n    return h(r.mk(5)) + b }}\n"
            ),
            TWO,
            56,
        ),
        (
            "option",
            "use r;\nfn o(n: i64) -> Option<i64> { return Some(n) }\n\
             fn score() -> i64 { let a: i64 = match r.mk(5) { Some(x, y) => x * 10 + y, _ => 9 };\n    \
             let b: i64 = match o(3) { Some(x) => x, _ => 8 };\n    return a + b }\n"
                .to_string(),
            PAIR,
            56,
        ),
        (
            "word_in_a_text",
            format!(
                "use r;\nfn score() -> i64 {{ let s: string = \"Result<i64>\";\n    \
                 let a: i64 = match r.mk(5) {{ {own} }};\n    return a + s.len() }}\n"
            ),
            TWO,
            64,
        ),
        (
            "word_in_a_comment",
            format!(
                "use r;\n// a Result<i64, i64>\n\
                 fn score() -> i64 {{ return match r.mk(5) {{ {own} }} }}\n"
            ),
            TWO,
            53,
        ),
    ] {
        assert_both(&format!("two_sums_{stem}"), &main, &[("r", module)], value);
    }
}

#[test]
fn another_number_of_parts_than_the_enum_has_is_refused() {
    let two = "match x { Ok(a, b) => a * 10 + b, Err(e) => e }";
    let of_built_in = format!(
        "use r;\n{HALF}fn h(x: Result<i64, i64>) -> i64 {{ {two} }}\n\
         fn score() -> i64 {{ return h(half(10)) }}\n"
    );
    let direct =
        format!("use r;\n{HALF}fn score() -> i64 {{ let x = half(10);\n    return {two} }}\n");
    let three_parts = "use r;\n\
         fn h(x: Result) -> i64 { match x { Ok(a, b, c) => a * 10 + b, Err(e) => e } }\n\
         fn score() -> i64 { return h(mk(5)) }\n";
    let one_part = format!(
        "use r;\n{HALF}fn score() -> i64 {{ let b: i64 = match half(6) {{ Ok(x) => x, Err(e) => e }};\n    \
         let a: i64 = match r.mk(5) {{ Ok(x) => x, Err(e) => e }};\n    return a + b }}\n"
    );
    let missing = "use r;\n\
         fn h(x: Result) -> i64 { match x { Ok(a) => a, Err(e) => e + 50 } }\n\
         fn score() -> i64 { return h(mk(-1)) }\n";
    let plain = "pub fn one() -> i64 { return 1 }\n";
    for (stem, main, module) in [
        ("built_in", of_built_in.as_str(), plain),
        ("built_in_beside", of_built_in.as_str(), TWO),
        ("built_in_name", direct.as_str(), plain),
        ("built_in_name_beside", direct.as_str(), TWO),
        ("one_beside", one_part.as_str(), TWO),
        ("three", three_parts, TWO),
        ("missing", missing, THREE),
    ] {
        assert_refused(
            &format!("own_pattern_{stem}"),
            main,
            &[("r", module)],
            &["error["],
        );
    }
}
