// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number that only the run knows and that goes into a narrower part of a list, a map or a set
//! is cut there. The type check names the place.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, check};

const CUT: &str = "is cut to";

/// The check warns `times` times that a number of `main` is cut, and the build gives `value`.
fn cut(stem: &str, main: &str, value: i64, times: usize) {
    let (status, text) = check(stem, main, &[]);
    assert_eq!(status, 0, "{stem}: a warning, not a refusal\n{text}");
    assert_eq!(text.matches(CUT).count(), times, "{stem}:\n{text}");
    assert_build(stem, main, &[], value);
}

/// Mutant: `warn_cut` returns at once: each number is cut without a word.
#[test]
fn a_computed_number_over_the_width_has_a_warning() {
    let value = "fn kept(v: i64) -> i64 { let mut m: map<i64, u8> = {}; m.insert(1, v)
    if m.get(1) == v { return 1 }
    return 2 }
fn score() -> i64 { return kept(300) }";
    cut("cut_map_value", value, 2, 1);
    let key = "fn count(a: i64, b: i64) -> i64 { let mut m: map<u8, i64> = {}
    m.insert(a, 1)
    m.insert(b, 2)
    return m.len() }
fn score() -> i64 { return count(44, 300) }";
    cut("cut_map_key", key, 1, 2);
    let by_name = "import std.vec
fn kept(x: i64) -> i64 { let mut v: Vec<u8> = vec_new()
    v = vec_push(v, x)
    if vec_get(v, 0) == x { return 1 }
    return 2 }
fn score() -> i64 { return kept(300) }";
    cut("cut_vec_push", by_name, 2, 1);
    // `mindc test` runs a list of std, and no map and no set.
    assert_both("cut_vec_push", by_name, &[], 2);
    let set = "fn kept(x: i64) -> i64 { let mut s: set<u8> = {}
    s.insert(x)
    if s.contains(44) { return 1 }
    return 2 }
fn score() -> i64 { return kept(300) }";
    cut("cut_set_element", set, 1, 1);
}

/// Mutant: the warning asks for the type only and not for the value of a constant, or it does
/// not see the cast.
#[test]
fn a_number_that_fits_has_none() {
    let fits = "const N: i64 = 44
fn put(v: u8, w: i64) -> i64 { let mut m: map<i64, u8> = {}
    m.insert(1, N)
    m.insert(2, 45)
    m.insert(3, v)
    m.insert(4, w as u8)
    return (m.get(1) as i64) + (m.get(2) as i64) + (m.get(3) as i64) + (m.get(4) as i64) }
fn score() -> i64 { return put(46, 300) }";
    cut("cut_none", fits, 179, 0);
}
