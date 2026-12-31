// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A range bound of a counting `for` loop is a full expression (row 192,
//! MINDC-RANGE-EXPR-BOUND).
//!
//! The specification (`spec/v1.0/grammar-syntax.ebnf`, `ForExpression`) gives
//! `for p in a..b B` two bounds that are each an `Expression`, and says that a
//! name before the loop block starts the block, never a record literal. The
//! parser read each bound as one atom, so `for y in 1..h-1 {` failed with
//! "expected '{', found '-'", and `for x in a..b { }` read `b { }` as an empty
//! record literal.
//!
//! Each row is one program that runs on four routes: `mindc check`, the MLIR
//! executable, the native executable and the `mindc test` evaluator. `want` is
//! computed by hand (written in the comment of each row). The native route is
//! pinned per row: it either runs and agrees, or it names the `lane.` or `native.` key
//! that refuses the form. `a..=b` includes `b` for a literal end and for an expression
//! end, also when `b` is the largest value of its type. The native route refuses
//! each `..=` by name (`INCLUSIVE`), because its frozen compiler reads `=` as the end.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::legs::{self, Native};

const TARGET: &str = "range_bound_expr";
const PRELUDE: &str = "fn double(x: i64) -> i64 { return x * 2; }\n";
/// The answer of the native route to each `..=`.
const INCLUSIVE: &str = "refused:native.inclusive_range";

fn main_src(body: &str) -> String {
    format!("{PRELUDE}fn main() -> i64 {{\n{body}}}\n")
}

fn test_src(body: &str, want: i64) -> String {
    format!(
        "{PRELUDE}fn body() -> i64 {{\n{body}}}\n\n#[test]\nfn test_body() {{\n    let r: i64 = body();\n    assert r == {want};\n}}\n"
    )
}

fn native_word(n: &Native) -> String {
    match n {
        Native::Ran(_) => "ran".to_string(),
        Native::Refused(k) => format!("refused:{k}"),
        Native::Failed(_) => "failed".to_string(),
    }
}

/// Run one row on every route. `native` is `ran` or `refused:<key>`.
fn row(stem: &str, body: &str, want: i64, native: &str) {
    let (rc, out) = legs::check(TARGET, stem, &main_src(body));
    assert_eq!(rc, 0, "{stem}: mindc check refused the program:\n{out}");

    if let Some(code) = legs::mlir_exit(TARGET, stem, &main_src(body)) {
        assert_eq!(i64::from(code), want, "{stem}: MLIR executable value");
    }

    let verdict = legs::native(TARGET, stem, &main_src(body));
    if let Native::Ran(code) = &verdict {
        assert_eq!(i64::from(*code), want, "{stem}: native image value");
    }
    println!("NATIVE {stem} {verdict:?}");
    assert_eq!(
        native_word(&verdict),
        native,
        "{stem}: native route: {verdict:?}"
    );

    let (rc, out) = legs::eval_test(TARGET, stem, &test_src(body, want));
    assert_eq!(rc, 0, "{stem}: mindc test failed:\n{out}");
    assert!(
        out.contains("1 passed; 0 failed"),
        "{stem}: mindc test ran no test:\n{out}"
    );
}

/// A refused program: `mindc check` ends with status 1 (a diagnostic, never a
/// panic, which is 101) and says `needle`.
fn refused(stem: &str, body: &str, needle: &str) {
    let (rc, out) = legs::check(TARGET, stem, &main_src(body));
    assert_eq!(rc, 1, "{stem}: want a refusal with status 1:\n{out}");
    assert!(out.contains(needle), "{stem}: no `{needle}` in:\n{out}");
}

#[test]
fn bound_minus_one() {
    // y = 1, 2, 3 -> 6
    row(
        "sub1",
        "    let h: i64 = 5;\n    let mut s: i64 = 0;\n    for y in 1..h-1 {\n        s = s + y;\n    }\n    return s;\n",
        6,
        "ran",
    );
}

#[test]
fn bound_plus_one() {
    // x = 0..4 -> 10
    row(
        "add1",
        "    let n: i64 = 4;\n    let mut s: i64 = 0;\n    for x in 0..n+1 {\n        s = s + x;\n    }\n    return s;\n",
        10,
        "ran",
    );
}

#[test]
fn bound_product() {
    // x = 1..5 -> 15
    row(
        "mul2",
        "    let a: i64 = 1;\n    let b: i64 = 3;\n    let mut s: i64 = 0;\n    for x in a..b*2 {\n        s = s + x;\n    }\n    return s;\n",
        15,
        "ran",
    );
}

#[test]
fn parenthesised_bounds() {
    // (0..4) -> 6, then (2..5) -> 9
    row(
        "paren",
        "    let a: i64 = 1;\n    let b: i64 = 3;\n    let n: i64 = 4;\n    let mut s: i64 = 0;\n    for x in 0..(n) {\n        s = s + x;\n    }\n    for x in (a+1)..(b+2) {\n        s = s + x;\n    }\n    return s;\n",
        15,
        "ran",
    );
}

#[test]
fn start_is_an_expression() {
    // x = 2..4 -> 9
    row(
        "start_expr",
        "    let a: i64 = 1;\n    let b: i64 = 5;\n    let mut s: i64 = 0;\n    for x in a+1..b {\n        s = s + x;\n    }\n    return s;\n",
        9,
        "ran",
    );
}

#[test]
fn bound_with_a_call() {
    // double(3) - 1 = 5 -> x = 0..4 -> 10
    row(
        "call_bound",
        "    let n: i64 = 3;\n    let mut s: i64 = 0;\n    for x in 0..double(n)-1 {\n        s = s + x;\n    }\n    return s;\n",
        10,
        "ran",
    );
}

#[test]
fn negative_start() {
    // x = -2..2 -> 5 iterations
    row(
        "neg_start",
        "    let mut c: i64 = 0;\n    for x in -2..3 {\n        c = c + 1;\n    }\n    return c;\n",
        5,
        "ran",
    );
}

#[test]
fn reversed_range_is_empty() {
    // 5..h-1 with h = 3 is 5..2: no iteration
    row(
        "reversed",
        "    let h: i64 = 3;\n    let mut c: i64 = 0;\n    for x in 5..h-1 {\n        c = c + 1;\n    }\n    return c + 7;\n",
        7,
        "ran",
    );
}

#[test]
fn nested_interior_loops() {
    // the interior of a 5 x 4 grid: 3 x 2 -> 6
    row(
        "interior",
        "    let h: i64 = 5;\n    let w: i64 = 4;\n    let mut c: i64 = 0;\n    for y in 1..h-1 {\n        for x in 1..w-1 {\n            c = c + 1;\n        }\n    }\n    return c;\n",
        6,
        "ran",
    );
}

#[test]
fn bound_is_evaluated_once() {
    // n + 1 is read once (4), though the body raises n: 4 iterations
    row(
        "once",
        "    let mut n: i64 = 3;\n    let mut c: i64 = 0;\n    for x in 0..n+1 {\n        n = n + 1;\n        c = c + 1;\n    }\n    return c;\n",
        4,
        "ran",
    );
}

#[test]
fn a_name_before_the_block_is_not_a_record_literal() {
    // `b { }` and `b {}` must start the block, whatever the spacing: 3 + 10
    row(
        "struct_ambiguity",
        "    let a: i64 = 1;\n    let b: i64 = 4;\n    let mut s: i64 = 0;\n    for x in a..b { }\n    for x in a..b {}\n    for x in 0..b {\n        s = s + 1;\n    }\n    return s + 10;\n",
        14,
        "ran",
    );
}

#[test]
fn inclusive_range_with_a_literal_end() {
    // 0..=3 is 0..4 -> 6
    row(
        "incl_literal",
        "    let mut s: i64 = 0;\n    for x in 0..=3 {\n        s = s + x;\n    }\n    return s;\n",
        6,
        INCLUSIVE,
    );
}

#[test]
fn inclusive_range_with_a_computed_end() {
    // 0..=3 is 6
    row(
        "incl_computed",
        "    let b: i64 = 3;\n    let mut s: i64 = 0;\n    for x in 0..=b {\n        s = s + x;\n    }\n    return s;\n",
        6,
        INCLUSIVE,
    );
}

#[test]
fn the_bound_reads_the_variable_that_the_loop_shadows() {
    // the end `i + 1` is read once, before the loop binds its own `i`: 4 iterations
    // (the native lane refuses the shadow: native.loop_body_shadow)
    row(
        "shadowed_var",
        "    let i: i64 = 3;\n    let mut c: i64 = 0;\n    for i in 0..i+1 {\n        c = c + 1;\n    }\n    return c;\n",
        4,
        "refused:native.loop_body_shadow",
    );
}

#[test]
fn inclusive_range_at_the_largest_value_reaches_it_and_ends() {
    // three turns, the last on the largest value: no step goes past it
    row(
        "incl_max",
        "    let mut s: i64 = 0;\n    let mut last: i64 = 0;\n    for x in 9223372036854775805..=9223372036854775807 {\n        s = s + 1;\n        last = x;\n    }\n    return s + (last - 9223372036854775805);\n",
        5,
        INCLUSIVE,
    );
}

/// `for x in a..=end` that counts its turns, from `a` with the type `ty`.
fn turns(ty: &str, a: &str, end: &str) -> String {
    format!(
        "    let a: {ty} = {a};\n    let mut s: i64 = 0;\n    for x in a..={end} {{\n        s = s + 1;\n    }}\n    return s;\n"
    )
}

#[test]
fn inclusive_range_at_the_largest_unsigned_value_reaches_it_and_ends() {
    // 18446744073709551610 ..= max is 6 turns
    let body = turns("u64", "18446744073709551610", "18446744073709551615");
    row("incl_max_u64", &body, 6, "refused:lane.type.int_width");
    let hex = turns("u64", "18446744073709551610", "0xFFFFFFFFFFFFFFFF");
    row("incl_max_hex", &hex, 6, "refused:lane.type.int_width");
}

#[test]
fn inclusive_range_whose_end_is_no_number_of_a_type_is_refused() {
    // the word of 18446744073709551615 is -1, so the end was read as 1
    let body = turns("i64", "-3", "-18446744073709551615");
    refused("incl_below_i64", &body, "inclusive");
}

#[test]
fn inclusive_range_up_to_the_smallest_value_has_one_turn() {
    let lowest = "-9223372036854775808";
    row("incl_min", &turns("i64", lowest, lowest), 1, INCLUSIVE);
}

#[test]
fn inclusive_range_beside_the_largest_values_keeps_its_count() {
    let unsigned = "refused:lane.type.int_width";
    let below = turns("u64", "18446744073709551605", "18446744073709551610");
    row("incl_u64", &below, 6, unsigned);
    let across = turns("u64", "9223372036854775800", "9223372036854775808");
    row("incl_u64_across", &across, 9, unsigned);
    row("incl_minus_one", &turns("i64", "-5", "-1"), 5, INCLUSIVE);
}

#[test]
fn inclusive_range_at_the_largest_u64_value_reaches_it_and_ends() {
    // this literal is kept as -1: one past it would be 0, so the loop stops on the end
    row(
        "incl_max_u64_lit",
        "    let a: u64 = 18446744073709551610;\n    let mut s: i64 = 0;\n    for x in a..=18446744073709551615 {\n        s = s + 1;\n    }\n    return s;\n",
        6,
        "refused:lane.type.int_width",
    );
}

#[test]
fn a_range_is_not_a_value() {
    refused(
        "range_value",
        "    let r: i64 = 0..4;\n    return 0;\n",
        "error",
    );
}

#[test]
fn a_range_needs_both_bounds() {
    refused(
        "no_end",
        "    for x in 0.. {\n    }\n    return 0;\n",
        "error",
    );
    refused(
        "no_start",
        "    for x in ..4 {\n    }\n    return 0;\n",
        "error",
    );
}

#[test]
fn a_range_has_one_dot_pair() {
    refused(
        "two_ranges",
        "    for x in 0..2..4 {\n    }\n    return 0;\n",
        "error",
    );
}

#[test]
fn the_formatter_keeps_each_form_and_is_idempotent() {
    let src = "fn main() -> i64 {\n    let h: i64 = 5;\n    let mut s: i64 = 0;\n    for y in 1..h-1 {\n        s = s + y;\n    }\n    for x in (0)..(h*2) {\n        s = s + x;\n    }\n    return s;\n}\n";
    let (text, again) = legs::fmt_roundtrip(TARGET, "fmt_bounds", src);
    assert!(
        text.contains("for y in 1..h - 1 {"),
        "bound kept as an expression:\n{text}"
    );
    assert_eq!(again, 0, "mindc fmt --check on the formatted text:\n{text}");
    let (rc, out) = legs::check(TARGET, "fmt_bounds_check", &text);
    assert_eq!(rc, 0, "the formatted text must check:\n{out}");
    // the inclusive literal end
    let incl = "fn main() -> i64 {\n    let mut s: i64 = 0;\n    for x in 0..=3 {\n        s = s + x;\n    }\n    return s;\n}\n";
    let (text, again) = legs::fmt_roundtrip(TARGET, "fmt_incl", incl);
    // The formatter written in MIND keeps the spelling. The older one in Rust wrote `0..4`.
    assert!(
        text.contains("for x in 0..=3 {") || text.contains("for x in 0..4 {"),
        "inclusive end:\n{text}"
    );
    assert_eq!(again, 0, "{text}");
}
