// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `for v in a..=b`, where `a..b + 1` cannot say it: the end is an expression, or it
//! is the largest value of its type. The end is read once, a start past the end runs
//! no time, `continue` and `break` apply, and no step goes past the end. The native
//! route refuses each `..=` by name. A bound of a range is an integer.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::legs::{self, Native};

const TARGET: &str = "inclusive_for_run";

fn main_src(body: &str) -> String {
    format!("fn main() -> i64 {{\n{body}}}\n")
}

/// `check` accepts, the MLIR program and the evaluator give `want`.
fn row(stem: &str, body: &str, want: i64) {
    let src = main_src(body);
    let (rc, out) = legs::check(TARGET, stem, &src);
    assert_eq!(rc, 0, "{stem}: check refused:\n{out}");
    if let Some(code) = legs::mlir_exit(TARGET, stem, &src) {
        assert_eq!(i64::from(code), want, "{stem}: mlir");
    }
    let test = format!(
        "fn body() -> i64 {{\n{body}}}\n\n#[test]\nfn test_body() {{\n    assert body() == {want};\n}}\n"
    );
    let (rc, out) = legs::eval_test(TARGET, stem, &test);
    assert_eq!(rc, 0, "{stem}: mindc test:\n{out}");
    assert!(
        out.contains("1 passed; 0 failed"),
        "{stem}: no test:\n{out}"
    );
}

#[test]
fn the_end_is_read_once() {
    row(
        "once",
        "    let mut n: i64 = 3;\n    let mut c: i64 = 0;\n    for x in 0..=n {\n        n = n + 10;\n        c = c + 1;\n    }\n    return c;\n",
        4,
    );
}

#[test]
fn a_start_past_the_end_runs_zero_times() {
    row(
        "empty",
        "    let e: i64 = 3;\n    let mut c: i64 = 0;\n    for x in 5..=e {\n        c = c + 1;\n    }\n    return c + 7;\n",
        7,
    );
}

#[test]
fn continue_and_break_apply() {
    row(
        "jump",
        "    let e: i64 = 8;\n    let mut s: i64 = 0;\n    for x in 1..=e {\n        if x == 3 { continue; }\n        if x == 6 { break; }\n        s = s + x;\n    }\n    return s;\n",
        12,
    );
}

#[test]
fn a_continue_at_the_last_value_ends_the_loop() {
    row(
        "last",
        "    let e: i64 = 9223372036854775807;\n    let mut c: i64 = 0;\n    for x in e..=e {\n        c = c + 1;\n        continue;\n    }\n    return c;\n",
        1,
    );
}

#[test]
fn the_name_and_the_body_keep_the_loop_their_own() {
    row(
        "names",
        "    let x: i64 = 40;\n    let n: i64 = 3;\n    let mut s: i64 = 0;\n    for x in 0..=n {\n        let x: i64 = 1;\n        s = s + x;\n    }\n    return s + x;\n",
        44,
    );
}

#[test]
fn a_nested_inclusive_loop_needs_no_while() {
    row(
        "nested",
        "    let n: i64 = 3;\n    let mut s: i64 = 0;\n    for y in 1..=n - 1 {\n        for x in 1..=n {\n            if x == 2 { continue; }\n            s = s + y;\n        }\n    }\n    return s;\n",
        6,
    );
}

#[test]
fn a_narrow_type_reaches_its_largest_value() {
    row(
        "u8",
        "    let a: u8 = 253;\n    let b: u8 = 255;\n    let mut c: i64 = 0;\n    let mut last: i64 = 0;\n    for x in a..=b {\n        c = c + 1;\n        last = x as i64;\n    }\n    return c * 10 + (last - 250);\n",
        35,
    );
    row(
        "i32",
        "    let a: i32 = 2147483645;\n    let b: i32 = 2147483647;\n    let mut c: i64 = 0;\n    for x in a..=b { c = c + 1; }\n    return c;\n",
        3,
    );
}

#[test]
fn a_collapse_of_an_inclusive_loop_keeps_the_last_value() {
    row(
        "collapse",
        "    let n: i64 = 10;\n    let mut s: i64 = 0;\n    #[collapse]\n    for i in 0..=n {\n        s = s + i;\n    }\n    return s;\n",
        55,
    );
}

#[test]
fn the_native_route_refuses_by_name() {
    let body = "    let n: i64 = 3;\n    for x in 0..=n { }\n    return 0;\n";
    let verdict = legs::native(TARGET, "native", &main_src(body));
    match verdict {
        Native::Failed(out) => assert!(out.contains("native.inclusive_range"), "{out}"),
        Native::Ran(code) => panic!("the native route ran it: {code}"),
        Native::Refused(key) => panic!("refused by another rule: {key}"),
    }
}

#[test]
fn a_bound_that_is_a_float_is_refused() {
    for (stem, header) in [
        ("float_end", "0..=b"),
        ("float_excl", "0..b"),
        ("float_from", "b..9"),
    ] {
        let src = main_src(&format!(
            "    let b: f64 = 3.0;\n    for x in {header} {{ }}\n    return 0;\n"
        ));
        let (rc, out) = legs::check(TARGET, stem, &src);
        assert_eq!(rc, 1, "{stem}: {out}");
        assert!(
            out.contains("E2005") && out.contains("as i64"),
            "{stem}: {out}"
        );
    }
}
