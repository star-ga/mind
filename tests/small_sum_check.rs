// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A calculation on small integers has the width of its operands, also where the result goes into
//! 64 bits: a number that needs more bits is cut before. The check names each such calculation.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test small_sum_check`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, check};

const WORDS: &str = "a result that needs more bits is cut before it goes into";

/// `body` after two integers `a` and `b` of the type `ty`.
fn main_of(ty: &str, body: &str) -> String {
    format!(
        "fn wide(n: i64) -> i64 {{ return n }}\nfn score() -> i64 {{\n    \
         let v: array<{ty}> = [100, 90]\n    let a = v[0]\n    let b = v[1]\n    \
         let mut s: i64 = 0\n    {body}\n}}"
    )
}

#[test]
fn a_small_calculation_that_goes_into_64_bits_is_named() {
    for (stem, body) in [
        ("let", "let n: i64 = a + b\n    return n"),
        ("return", "return a * b"),
        ("argument", "return wide(a + b)"),
        ("operand", "s = s + a * b\n    return s"),
        ("shift", "return a << 4"),
        ("half", "return (a + b) / 2"),
        ("difference", "return b - a"),
    ] {
        for ty in ["u8", "i16", "u32", "i32"] {
            let (rc, log) = check(&format!("small_sum_{ty}_{stem}"), &main_of(ty, body), &[]);
            assert_eq!(rc, 0, "{ty} {stem}: {log}");
            assert_eq!(log.matches(WORDS).count(), 1, "{ty} {stem}: {log}");
        }
    }
}

/// The counter has the type of its bounds, so its product is cut to that width.
#[test]
fn a_calculation_with_a_small_counter_is_named() {
    let body = "for i in 0..a { s = s + i * i }\n    return s";
    let (rc, log) = check("small_sum_counter", &main_of("i32", body), &[]);
    assert_eq!(rc, 0, "{log}");
    assert_eq!(log.matches(WORDS).count(), 1, "{log}");
}

#[test]
fn a_calculation_that_keeps_its_number_has_no_word() {
    for (stem, body) in [
        ("cast", "return (a as i64) + (b as i64)"),
        ("one_cast", "return (a as i64) * b"),
        ("same_width", "let n = a + b\n    return n as i64"),
        ("quotient", "return a / b"),
        ("read", "return a"),
        (
            "counter",
            "for i in 0..a { s = s + (i as i64) * i }\n    return s",
        ),
        ("known", "let k: i32 = 5\n    return k * 200 + 1"),
        ("wide_number", "let z: i64 = a * 3000000000\n    return z"),
    ] {
        let (rc, log) = check(&format!("small_word_{stem}"), &main_of("i32", body), &[]);
        assert_eq!(rc, 0, "{stem}: {log}");
        assert!(!log.contains(WORDS), "{stem}: {log}");
    }
}

#[test]
fn the_values_are_the_ones_of_the_width() {
    let cut = "let n: i64 = a + b\n    if n == 0 - 66 { return 1 }\n    return 0";
    assert_both("small_sum_cut", &main_of("i8", cut), &[], 1);
    let cast = main_of("i8", "return (a as i64) + b");
    assert_both("small_sum_whole", &cast, &[], 190);
}

#[test]
fn a_known_number_is_named_only_where_it_is_cut() {
    for (stem, ty, body, words) in [
        ("cut", "u8", "let k: u8 = 200\n    return k + 100", 1),
        ("half", "u8", "let k: u8 = 200\n    return (k + 100) / 2", 1),
        ("fits", "u8", "let k: u8 = 200\n    return k + 55", 0),
    ] {
        let (rc, log) = check(&format!("small_known_{stem}"), &main_of(ty, body), &[]);
        assert_eq!(rc, 0, "{stem}: {log}");
        assert_eq!(log.matches(WORDS).count(), words, "{stem}: {log}");
    }
}
