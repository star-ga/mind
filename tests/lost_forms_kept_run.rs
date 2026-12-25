// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Right programs of 0.10.6 keep their value, under `mindc test` and in a built program, and
//! the wrong program beside each one stays refused.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test lost_forms_kept_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused, check, eval_passes};

/// `score()` is `value`, and `mindc check` accepts the program with the warning `warning`.
fn assert_warned(stem: &str, main: &str, warning: &str, value: i64) {
    let (status, log) = check(stem, main, &[]);
    assert_eq!(status, 0, "{stem}: check must accept\n{log}");
    assert!(log.contains(warning), "{stem}: {warning:?}\n{log}");
    assert_both(stem, main, &[], value);
}

const ID: &str = "fn id<T>(x: T) -> T { x }\n";

/// Mutant: a bare number as the only argument that gives `T` fixes `T` to `i64` for the place.
#[test]
fn a_bare_number_of_a_generic_call_takes_a_place_that_holds_it() {
    let lost = format!("{ID}fn score() -> i64 {{ let a: u8 = id(200)\n a as i64 }}");
    assert_warned("number_u8", &lost, "narrowing", 200);
    let places = format!(
        "{ID}struct P {{ n: i32, m: u16 }}
fn double(n: i32) -> i32 {{ n * 2 }}
fn six() -> i32 {{ id(6) }}
fn score() -> i64 {{
    let mut p = P {{ n: id(7), m: 1 }}
    p.m = id(9)
    let a = double(id(4)) as i64
    let v: array<i32> = [id(4), id(5)]
    let mut w: array<i32> = []
    w.push(id(9))
    w[0] = id(6)
    let base: u8 = 3
    let r: u8 = base + id(1)
    let s: i8 = id(-7)
    (p.n as i64) + (p.m as i64) + a + (six() as i64) + (v[0] as i64) + (v[1] as i64)
        + (w[0] as i64) + (r as i64) - (s as i64)
}}"
    );
    assert_both("number_places", &places, &[], 56);
    let two = "fn pick<T>(a: T, b: T) -> T { b }
fn score() -> i64 { let y: u8 = pick(1, 7)\n y as i64 }";
    assert_both("number_twice", two, &[], 7);
}

/// A function that computes can leave the place: the cut is never silent.
#[test]
fn a_result_that_can_be_cut_is_warned() {
    let twice = "fn twice<T>(x: T) -> T { x * 2 }
fn score() -> i64 { let a: u8 = twice(200)\n a as i64 }";
    assert_warned("number_twice_cut", twice, "narrowing", 144);
}

/// Mutant: the result of such a call fits each place.
#[test]
fn a_number_that_the_place_does_not_hold_stays_refused() {
    let needles = ["E2001", "cannot hold this value of type `i64`"];
    for (stem, line) in [
        ("over", "let a: u8 = id(300)\n a as i64"),
        ("below", "let a: u8 = id(-7)\n a as i64"),
        ("second", "let a: u8 = pick(1, 300)\n a as i64"),
        ("truth", "let a: u8 = id(true)\n a as i64"),
        ("written", "let n: i64 = 5\n let a: u8 = id(n)\n a as i64"),
        ("plain", "let a: u8 = plain(5)\n a as i64"),
    ] {
        let main = format!(
            "{ID}fn pick<T>(a: T, b: T) -> T {{ a }}\nfn plain(x: i64) -> i64 {{ x }}\n\
             fn score() -> i64 {{ {line} }}"
        );
        assert_refused(stem, &main, &[], &needles);
    }
}

fn constant(value: &str) -> String {
    format!("const N: i64 = 0;\nconst Z: i64 = {value};\nfn score() -> i64 {{ Z }}")
}

/// Mutant: each arm of a `match` counts as reached.
#[test]
fn an_arm_that_is_not_taken_does_not_divide() {
    for (stem, value, expected) in [
        ("rest", "match 1 { 1 => 5, _ => 1 / 0 }", 5),
        ("first", "match 1 { 0 => 1 / 0, _ => 5 }", 5),
        ("named", "match N { 0 => 2, _ => 1 / 0 }", 2),
    ] {
        assert_both(stem, &constant(value), &[], expected);
    }
}

/// Mutant: no arm of a `match` counts as reached.
#[test]
fn a_division_that_surely_runs_stays_refused() {
    for (stem, value) in [
        ("taken", "match 1 { 1 => 1 / 0, _ => 5 }"),
        ("taken_rest", "match 2 { 1 => 5, _ => 1 / 0 }"),
        ("matched", "match 1 / 0 { 1 => 5, _ => 2 }"),
        ("bound", "match 1 { x => 1 / 0 }"),
    ] {
        assert_refused(stem, &constant(value), &[], &["divides by zero"]);
    }
}

fn zero(arms: &str, call: &str) -> String {
    format!(
        "const ZERO: i64 = 0;\nfn f(v: i64) -> i64 {{ match v {{ {arms} }} }}\n\
         fn score() -> i64 {{ {call} }}"
    )
}

/// Mutant: each constant as a bare name is refused, or the warning is not given.
#[test]
fn a_constant_that_hides_no_arm_keeps_its_value() {
    for (stem, arms, call, value) in [
        ("last", "1 => 10, ZERO => 5", "f(0)", 5),
        ("only", "ZERO => v + 1", "f(4)", 5),
        (
            "guarded",
            "ZERO if v > 3 => 1, _ => 2",
            "f(5) * 10 + f(0)",
            12,
        ),
    ] {
        assert_warned(stem, &zero(arms, call), "pattern_binds", value);
    }
}

#[test]
fn a_constant_that_hides_an_arm_stays_refused() {
    let needles = ["E2301", "x if x == ZERO"];
    assert_refused("hidden", &zero("ZERO => 5, _ => 10", "f(5)"), &[], &needles);
}

const MIN: (&str, &str) = ("defs", "pub const Min: i64 = 100;\n");
const OTHER: (&str, &str) = ("defs", "pub const Other: i64 = 100;\n");

fn level(arms: &str) -> String {
    format!(
        "import defs;\nenum Level {{ Min, Max(i64) }}\n\
         fn rank(l: Level) -> i64 {{ match l {{ {arms} }} }}\n\
         fn score() -> i64 {{ rank(Level::Min) * 10 + rank(Level::Max(3)) }}"
    )
}

/// Mutant: an imported constant wins over the variant, or `mindc test` binds each value to the
/// bare name of a variant. The build refuses a bare variant before the last arm, as it did.
#[test]
fn an_own_variant_wins_over_an_imported_constant_under_mindc_test() {
    for (stem, arms) in [
        ("bare", "Min => 1, Max(n) => n"),
        ("written", "Min => 1, Level::Max(n) => n"),
    ] {
        for (kind, module) in [("constant", MIN), ("none", OTHER)] {
            let stem = format!("own_variant_{stem}_{kind}");
            let (ok, log) = eval_passes(&stem, &level(arms), &[module], 13);
            assert!(ok, "{stem}: mindc test must give 13\n{log}");
            assert_refused(&stem, &level(arms), &[module], &["E2301"]);
        }
    }
    let statement = "import defs;\nenum Level { Min, Max(i64) }\n\
         fn score() -> i64 { let l = Level::Max(3)\n let mut r = 0\n \
         match l { Min => { r = 1 } Max(n) => { r = n } }\n r }";
    let (ok, log) = eval_passes("own_variant_statement", statement, &[MIN], 3);
    assert!(ok, "mindc test must give 3\n{log}");
    let last = level("Level::Max(n) => n, Min => 1");
    assert_both("own_variant_last", &last, &[MIN], 13);
}

/// No other arm says that the matched value is a `Level`: the constant can be meant.
#[test]
fn a_constant_beside_no_variant_stays_refused() {
    let main = level("Min => 1, _ => 2");
    let (ok, log) = eval_passes("own_variant_unsure", &main, &[MIN], 12);
    assert!(!ok && log.contains("E2301"), "must be refused\n{log}");
}

const STRUCT: &str = "struct C { n: i64 }\n";

/// Mutant: the parentheses around an `if` statement read its value.
#[test]
fn an_if_statement_in_parentheses_needs_no_else() {
    for (stem, body) in [
        ("statement", "(if c.n == 1 { c.n = 3; })\n c.n"),
        ("twice", "((if c.n == 1 { c.n = 3; }));\n c.n"),
        (
            "arm",
            "match c.n { 1 => (if c.n == 1 { c.n = 3; }), _ => (if c.n == 0 { c.n = 9; }), }\n c.n",
        ),
        (
            "arm_block",
            "match c.n { 1 => { (if c.n == 1 { c.n = 3; }) } _ => {} }\n c.n",
        ),
        (
            "branch",
            "if c.n == 1 { (if c.n == 1 { c.n = 3; }); }\n c.n",
        ),
        ("loop", "for i in 0..3 { (if c.n == 1 { c.n = 3; }) }\n c.n"),
    ] {
        let main = format!("{STRUCT}fn score() -> i64 {{ let mut c = C {{ n: 1 }}\n {body} }}");
        assert_both(&format!("paren_{stem}"), &main, &[], 3);
    }
    let store = format!(
        "{STRUCT}fn set(c: &mut C) {{ (if c.n == 1 {{ c.n = 3; }}); }}\n\
         fn score() -> i64 {{ let mut c = C {{ n: 1 }}\n set(&mut c)\n c.n }}"
    );
    assert_both("paren_unit_function", &store, &[], 3);
}

#[test]
fn a_value_of_an_if_without_else_stays_refused() {
    for (stem, body) in [
        ("let", "let x = (if c == 1 { 3 });\n x"),
        ("twice", "let x = ((if c == 1 { 3 }));\n x"),
        ("operand", "1 + (if c == 1 { 3 })"),
        ("argument", "same((if c == 1 { 3 }))"),
        ("returned", "return (if c == 1 { 3 })"),
        ("tail", "(if c == 1 { 3 })"),
        ("block", "let x = { (if c == 1 { 3 }) };\n x"),
        (
            "branch",
            "let x = if c == 1 { (if c == 2 { 3 }) } else { 2 };\n x",
        ),
        (
            "arm",
            "let x = match c { 1 => (if c == 2 { 3 }), _ => 2 };\n x",
        ),
    ] {
        let main =
            format!("fn same(x: i64) -> i64 {{ x }}\nfn score() -> i64 {{ let c = 1\n {body} }}");
        assert_refused(&format!("paren_value_{stem}"), &main, &[], &["E2001"]);
    }
    let unit = "fn f(c: i64) { (if c == 1 { 3 }) }\nfn score() -> i64 { let x = f(0)\n x }";
    assert_refused("paren_value_unit_tail", unit, &[], &["E2001"]);
}
