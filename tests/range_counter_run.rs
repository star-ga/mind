// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The counter of `for i in a..b` has the type of its bounds, and what is computed with it wraps at that
//! type, in a build and in `mindc test`. A cast gives a wider calculation. A `u64` counter can go
//! above the largest `i64`.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test range_counter_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, check};

fn score(statements: &str) -> String {
    format!("fn score() -> i64 {{\n    {statements}\n}}")
}

/// 1 when the sum of `value` over `0..n`, with `n` of the type `ty`, is `total`.
fn sum(ty: &str, n: i64, value: &str, total: i64) -> String {
    score(&format!(
        "let n: {ty} = {n}\n    let mut t = 0\n    for i in 0..n {{ t = t + {value} }}\n    if t == {total} {{ return 1 }}\n    return 0"
    ))
}

#[test]
fn a_product_wraps_at_the_type_of_the_bounds() {
    for (ty, n, value, total) in [
        ("i32", 100_000, "i * i", 18_103_503_627_376),
        ("u32", 100_000, "i * i", 153_876_009_788_528),
        ("i16", 300, "i * 200", 57_104),
        ("u8", 200, "(i + 100)", 28_636),
        ("u64", 5, "i * i", 30),
    ] {
        assert_both(&format!("cut_{ty}"), &sum(ty, n, value, total), &[], 1);
    }
}

#[test]
fn a_cast_gives_the_wider_product() {
    for (ty, n, value, total) in [
        (
            "i32",
            100_000,
            "(i as i64) * (i as i64)",
            333_328_333_350_000,
        ),
        (
            "u32",
            100_000,
            "(i as i64) * (i as i64)",
            333_328_333_350_000,
        ),
        ("i16", 300, "(i as i64) * 200", 8_970_000),
        ("u8", 200, "(i as i64) + 100", 39_900),
    ] {
        assert_both(&format!("wide_{ty}"), &sum(ty, n, value, total), &[], 1);
    }
}

/// A difference below 0 stays below 0 for a signed counter and behind a cast. For an unsigned counter it
/// is a large number, and the check says so.
#[test]
fn one_less_than_the_counter() {
    let turns = |ty: &str, body: &str, total: i64| {
        score(&format!(
            "let n: {ty} = 3\n    let mut t = 0\n    let v = [10, 20, 30]\n    \
             for i in 0..n {{ {body} }}\n    if t == {total} {{ return 1 }}\n    return 0"
        ))
    };
    for ty in ["u8", "u32", "u64", "usize", "i32"] {
        let i = if ty == "i32" { "i" } else { "(i as i64)" };
        for (stem, body, total) in [
            ("high", "let d = @ - 1; if d > 5 { t = t + 1 }", 0),
            ("low", "let d = @ - 1; if d < 0 { t = t + 1 }", 1),
            ("index", "let j = @ - 1; if j >= 0 { t = t + v[j] }", 30),
            ("half", "if (@ - 2) / 2 > 5 { t = t + 1 }", 0),
            ("none", "t = t + (0 - @)", -3),
        ] {
            let main = turns(ty, &body.replace('@', i), total);
            assert_both(&format!("less_{ty}_{stem}"), &main, &[], 1);
        }
    }
    for ty in ["u8", "u32", "u64", "usize"] {
        let main = turns(ty, "let d = i - 1; if d > 5 { t = t + 1 }", 1);
        assert_both(&format!("wraps_{ty}"), &main, &[], 1);
        let (rc, log) = check(&format!("wraps_check_{ty}"), &main, &[]);
        let told = log.contains("value_change") && log.contains("`(i as i64) - 1`");
        assert!(rc == 0 && told, "{ty}: {log}");
    }
}

#[test]
fn a_name_that_takes_the_counter_keeps_its_mark() {
    let main = score(
        "let n: u64 = 10\n    let mut at = -1\n    for i in 0..n { if i == 70 { at = i } }\n    \
         if at > 0 { return 1 }\n    if at < 5 { return 2 }\n    return 3",
    );
    assert_both("mark", &main, &[], 2);
}

#[test]
fn a_u64_beside_the_counter_stays_unsigned() {
    let main = score(
        "let n: u64 = 3\n    let mut h: u64 = 14695981039346656037\n    \
         for i in 0..n { h = (h ^ i) * 1099511628211 }\n    return (h >> 60) as i64",
    );
    assert_both("hash", &main, &[], 13);
    let main = score(
        "let n: u64 = 3\n    let mut t: u64 = 0\n    \
         for i in 0..n { let x: u64 = i; t = t + x }\n    return t as i64",
    );
    assert_both("place", &main, &[], 3);
}

#[test]
fn a_range_above_the_largest_i64_runs_its_turns() {
    for (stem, start) in [
        ("name", "a"),
        ("written", "9223372036854775809"),
        ("largest_i64", "9223372036854775807"),
    ] {
        let main = score(&format!(
            "let a: u64 = 9223372036854775809\n    let n: u64 = 9223372036854775812\n    \
             let mut t = 0\n    for i in {start}..n {{ if i > a {{ t = t + 1 }} }}\n    return t"
        ));
        assert_both(&format!("above_{stem}"), &main, &[], 2);
    }
    let main = score(
        "let n: u64 = 9223372036854775812\n    let mut t = 0\n    \
         for i in 0..n { t = t + i; if i == 4 { break } }\n    return t",
    );
    assert_both("above_end", &main, &[], 10);
}

/// A `u64` counter is a `u64`: a place of the type `i64` takes it with the warning for each such value.
#[test]
fn a_counter_with_an_unsigned_bound_goes_into_an_i64_with_a_warning() {
    for (stem, body, words) in [
        ("sum", "for i in 0..n { t = t + i }", 0),
        ("product", "for i in 0..n { t += i * i }", 0),
        ("let", "for i in 0..n { let x: i64 = i; t = x }", 0),
        (
            "push",
            "let mut v: array<i64> = []; for i in 0..n { v.push(i) }",
            0,
        ),
        (
            "word",
            "for i in 0..n { let x: u64 = i + 1; t = x as i64 }",
            0,
        ),
        ("beside", "for i in 0..n { t = i + n }", 1),
        ("high", "let a: u64 = 1; for i in a..n { t = i }", 1),
    ] {
        let main = score(&format!(
            "let n: u64 = 3\n    let mut t: i64 = 0\n    {body}\n    return t"
        ));
        let (rc, log) = check(&format!("sign_{stem}"), &main, &[]);
        assert_eq!(rc, 0, "{stem}: {log}");
        assert_eq!(log.matches("sign_change").count(), words, "{stem}: {log}");
    }
}
