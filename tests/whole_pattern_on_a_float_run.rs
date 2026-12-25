// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A whole number in a float place is held as that float, and a whole pattern or a whole constant
//! beside it is compared as a number: `2` fits 2.0, in the build and in `mindc test`.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test whole_pattern_on_a_float_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both_true, assert_refused};

const PLACE: &str = "struct P { v: f64 }\n";
const M: &str = "let k = match x { 2 => 7, _ => 9 }; if k == 7 { return 1; } return 0;";

fn score(body: &str) -> String {
    format!("{PLACE}fn score() -> i64 {{ {body} }}\n")
}

/// Each of them gave 7 on 0.10.6, where the place held the integer.
#[test]
fn a_whole_pattern_fits_a_whole_float() {
    for (stem, value) in [
        ("reassigned", "let mut x = 0.5; x = 2;"),
        ("reassigned_whole", "let mut x = 2.0; x = 2;"),
        ("field", "let p = P { v: 2 }; let x = p.v;"),
        (
            "branches",
            "let p = P { v: 2 }; let c = 1; let x = if c == 1 { p.v } else { p.v };",
        ),
        (
            "literal_branch",
            "let mut a = 0.5; a = 2; let c = 1; let x = if c == 1 { a } else { 1.5 };",
        ),
        ("integer_name", "let mut x = 0.5; let i = 2; x = i;"),
    ] {
        let main = score(&format!("{value} {M}"));
        assert_both_true(&format!("whole_pattern_{stem}"), &main, &[]);
    }
}

#[test]
fn a_whole_constant_beside_a_float_is_compared_as_a_number() {
    for (stem, test) in [
        ("equal", "x == 2"),
        ("not_equal", "x != 3"),
        ("less", "x < 3"),
        ("at_most", "x <= 2"),
        ("greater", "x > 1"),
        ("at_least", "x >= 2"),
        ("left", "1 < x"),
    ] {
        let main = score(&format!(
            "let mut x = 0.5; x = 2; if {test} {{ return 1; }} return 0;"
        ));
        assert_both_true(&format!("whole_beside_{stem}"), &main, &[]);
    }
}

/// The control: another number, and a float between two whole numbers, fit no such pattern.
#[test]
fn another_number_does_not_fit() {
    for (stem, value) in [("other", "x = 3;"), ("between", "x = 2.5;")] {
        let main = score(&format!(
            "let mut x = 0.5; {value} let k = match x {{ 2 => 7, _ => 9 }}; \
             if k == 9 {{ return 1; }} return 0;"
        ));
        assert_both_true(&format!("whole_pattern_not_{stem}"), &main, &[]);
    }
}

/// A whole number over the largest `i64` is held as its 64 bits, which are a number below zero:
/// `10000000000000000000` took -8446744073709551616.0. It is refused beside a float.
#[test]
fn a_whole_number_over_i64_beside_a_float_is_refused() {
    let over = "10000000000000000000";
    let pattern = |of: &str, number: &str| {
        format!("fn w(x: {of}) -> i64 {{ match x {{ {number} => 1, _ => 0, }} }}\n")
    };
    let call = "fn score() -> i64 { return w(2.0); }\n";
    let beside = |body: &str| score(&format!("let mut x = 0.5; x = 2.5; {body}"));
    for (stem, main) in [
        ("pattern", pattern("f64", over) + call),
        ("pattern_f32", pattern("f32", over) + call),
        ("pattern_below", pattern("f64", &format!("-{over}")) + call),
        (
            "pattern_name",
            beside(&format!("return match x {{ {over} => 1, _ => 0 }};")),
        ),
        (
            "equal",
            beside(&format!("if x == {over} {{ return 1; }} return 0;")),
        ),
        (
            "less",
            beside(&format!("if {over} < x {{ return 1; }} return 0;")),
        ),
        (
            "name",
            beside(&format!(
                "let big = {over}; if x == big {{ return 1; }} return 0;"
            )),
        ),
    ] {
        assert_refused(&format!("over_i64_{stem}"), &main, &[], &["E2408", over]);
    }
}

/// The control: the least and the largest `i64` are numbers that a pattern on a float has.
#[test]
fn the_ends_of_i64_are_patterns_on_a_float() {
    let main = "fn w(x: f64) -> i64 {\n    match x {\n        -9223372036854775808 => 1,\n        \
                9223372036854775807 => 2,\n        _ => 0,\n    }\n}\n\
                fn score() -> i64 {\n    let a = w(-9223372036854775808.0) * 10;\n    \
                if a + w(9223372036854775808.0) == 12 { return 1; }\n    return 0;\n}\n";
    assert_both_true("ends_of_i64", main, &[]);
}
