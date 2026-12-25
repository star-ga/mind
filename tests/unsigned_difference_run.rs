// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A difference of two unsigned values wraps, so it is never below 0. The type check names each
//! comparison that asks for it, at every width; the build and `mindc test` give one value.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, check};

/// `main` gives `value` on both routes; the check says `words`, or nothing about a sign.
fn asked(stem: &str, main: &str, value: i64, words: Option<&str>) {
    let (status, text) = check(stem, main, &[]);
    assert_eq!(status, 0, "{stem}: a warning, not a refusal\n{text}");
    match words {
        Some(words) => assert_eq!(text.matches(words).count(), 1, "{stem}:\n{text}"),
        None => assert!(!text.contains("below_zero"), "{stem}:\n{text}"),
    }
    assert_both(stem, main, &[], value);
}

fn compared(ty: &str, condition: &str) -> String {
    format!(
        "fn score() -> i64 {{ let used: {ty} = 5
    let free: {ty} = 3
    if {condition} {{ return 1 }}
    return 2 }}"
    )
}

/// Mutant: only a `u64` is asked, or only a side that stands at the left, or only 0.
#[test]
fn a_difference_is_never_below_zero() {
    for (stem, ty, condition) in [
        ("difference_u32", "u32", "free - used < 0"),
        ("difference_u16", "u16", "(free - used) < 0"),
        ("difference_right", "u8", "0 > free - used"),
        ("difference_minus", "u32", "free - used <= -1"),
        ("difference_u64", "u64", "free - used < -1"),
    ] {
        let words = format!("a `{ty}` is never below 0");
        asked(stem, &compared(ty, condition), 2, Some(&words));
    }
    let through_a_name = "fn score() -> i64 { let used: u32 = 5
    let free: u32 = 3
    let left = free - used
    if left < 0 { return 1 }
    return 2 }";
    let words = Some("a `u32` is never below 0");
    asked("difference_name", through_a_name, 2, words);
    let always = compared("u32", "free - used >= 0");
    let words = Some("a `u32` is always 0 or more");
    asked("difference_always", &always, 1, words);
}

/// Mutant: a signed difference, a comparison with another number or `==` has the warning too.
#[test]
fn a_comparison_that_can_answer_both_ways_has_no_warning() {
    asked(
        "difference_signed",
        &compared("i32", "free - used < 0"),
        1,
        None,
    );
    asked(
        "difference_other",
        &compared("u32", "used - free < 1"),
        2,
        None,
    );
    asked(
        "difference_equal",
        &compared("u32", "used - free == 0"),
        2,
        None,
    );
}
