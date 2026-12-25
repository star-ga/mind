// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Three forms of which only some uses are wrong: `mindc check` warns and exits 0.
//! `lost_change`: a `&mut` parameter gets a new value, which the caller does not see; not when
//! the function reads it in a `return` or in its tail, which gives the value back.
//! `infinite_float`: a float literal above the largest `f64` value.
//! `unknown_attribute`: a misspelled attribute, which has no effect.
//! Each line of a program here that has to be warned ends in `// warns`.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test value_warning_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

const T: &str = "value_warning_run";

/// A number, or a record with a literal, is warned one time for each parameter. A field store, a
/// record that another name holds, and a `let` of the same name are not; nor is a parameter that
/// the function gives back itself.
const LOST: &str = r#"struct Rec {
    n: i64,
}

fn number(n: &mut i64) -> i64 {
    n = n + 1; // warns
    n = n + 2;
    return 0;
}

fn compound(n: &mut i64, m: &mut u8) -> i64 {
    n += 1; // warns
    m = 2; // warns
    n += 1;
    0
}

fn record(r: &mut Rec, s: &mut Rec) -> i64 {
    r = Rec { n: 1 }; // warns
    s.n = 5;
    return s.n;
}

fn kept(n: &mut i64, r: &mut Rec, other: Rec) -> i64 {
    let mut n: i64 = 0;
    n = n + 1;
    r = other;
    return n + r.n;
}

fn inner(n: &mut i64, c: i64) -> i64 {
    if c > 0 {
        let mut n: i64 = 3;
        n = 4;
        print(n);
    }
    let mut i: i64 = 0;
    while i < c {
        n = 7; // warns
        i = i + 1;
    }
    return i;
}

fn used_up(n: &mut i64) -> i64 {
    let mut s: i64 = 0;
    while n > 0 {
        s = s + n;
        n = n - 1; // warns
    }
    return s;
}

fn hidden(n: &mut i64) -> i64 {
    n = 1; // warns
    let n: i64 = 3;
    return n;
}

fn next(n: &mut i64) -> i64 {
    n += 1;
    n
}

fn reset(p: &mut Rec) -> Rec {
    p = Rec { n: 5 };
    return p;
}

fn either(n: &mut i64, c: i64) -> i64 {
    n = n + 1;
    if c > 0 {
        n
    } else {
        0 - n
    }
}

fn main() -> i64 {
    return 0;
}
"#;

/// A constant, a local and a negated literal. `1e308` is finite.
const INFINITE: &str = r#"const TOP: f64 = 1e999; // warns

fn main() -> i64 {
    let big: f64 = 1.5e400; // warns
    let low: f64 = -1e999; // warns
    let fine: f64 = 1e308;
    if big > fine && low < 0.0 && TOP > fine {
        return 7;
    }
    return 0;
}
"#;

/// The lines of the `code` warnings of `mindc check`, which exits 0 with them, and its output.
fn warned(stem: &str, src: &str, code: &str) -> (Vec<usize>, String) {
    let (rc, out) = legs::check(T, stem, src);
    assert_eq!(rc, 0, "{stem}: {out}");
    let line = |l: &str| -> Option<usize> {
        let (_, at) = l.split_once(".mind:")?;
        at.split(':').next()?.parse().ok()
    };
    let tag = format!("::{code}]");
    let ours = out.lines().filter(|l| l.ends_with(&tag));
    let lines = ours.map(|l| line(l).expect("a line number")).collect();
    (lines, out)
}

fn marked(src: &str) -> Vec<usize> {
    let lines = src.lines().enumerate();
    let lines = lines.filter(|(_, l)| l.ends_with("// warns"));
    lines.map(|(i, _)| i + 1).collect()
}

#[test]
fn a_new_value_for_a_mut_parameter_is_warned_one_time() {
    let (lines, out) = warned("lost", LOST, "lost_change");
    assert_eq!(lines, marked(LOST), "{out}");
    let words = "the change of `n` does not reach the caller; if the caller needs it, return it \
                 and assign it at the call";
    assert!(out.contains(words), "{out}");
}

#[test]
fn a_literal_above_the_largest_f64_is_warned() {
    let (lines, out) = warned("infinite", INFINITE, "infinite_float");
    assert_eq!(lines, marked(INFINITE), "{out}");
    let words = "this float literal is larger than the largest `f64` value (about 1.8e308), so \
                 it is infinite";
    assert!(out.contains(words), "{out}");
}

/// `#[testing]` is no misspelling of `#[test]`: another tool may read it.
const NEAR: &str = r#"#[raw_memorx]
fn seven() -> i64 {
    return 7;
}

#[tests]
const TWO: i64 = 2;

#[testing]
fn main() -> i64 {
    return seven() + TWO;
}

#[test]
fn value() {
    assert seven() + TWO == 9;
}
"#;

#[test]
fn a_misspelled_attribute_is_warned_and_the_program_runs() {
    let (lines, out) = warned("near", NEAR, "unknown_attribute");
    assert_eq!(lines.len(), 2, "{out}");
    for words in [
        "unknown attribute `#[raw_memorx]`: write `#[raw_memory]`",
        "unknown attribute `#[tests]`: write `#[test]`",
    ] {
        assert!(out.contains(words), "{words}: {out}");
        let (rc, out) = legs::eval_test(T, "near_test", NEAR);
        assert_eq!(rc, 0, "{out}");
        assert!(out.contains(words), "mindc test, {words}: {out}");
    }
    if let Some(code) = legs::mlir_exit(T, "near", NEAR) {
        assert_eq!(code, 9, "the value of the build");
    }
}

/// Two misspelled attributes at one item are two warnings, each at its own place.
const TWICE: &str = r#"#[tests] // warns
#[colapse] // warns
fn seven() -> i64 {
    return 7;
}

fn main() -> i64 {
    return seven();
}
"#;

#[test]
fn two_misspelled_attributes_at_one_item_are_both_named() {
    let (lines, out) = warned("twice", TWICE, "unknown_attribute");
    assert_eq!(lines, marked(TWICE), "{out}");
}
