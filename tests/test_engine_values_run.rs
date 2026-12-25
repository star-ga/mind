// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each program gives one value under `mindc test` and in the built program.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test test_engine_values_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_build, eval_passes};

/// A name, the program without its `main` (it declares `score()`), its modules and the value.
type Case = (&'static str, &'static str, Modules<'static>, i64);

fn assert_cases(cases: &[Case]) {
    for (stem, main, modules, want) in cases {
        assert_both(stem, main, modules, *want);
    }
}

/// The value under `mindc test` alone: the built program refuses the form by name.
fn assert_under_test(cases: &[Case]) {
    for (stem, main, modules, want) in cases {
        let (ok, log) = eval_passes(stem, main, modules, *want);
        assert!(ok, "{stem}: mindc test must give {want}:\n{log}");
        let (ok, log) = eval_passes(stem, main, modules, want + 1);
        assert!(!ok, "{stem}: a wrong score must fail:\n{log}");
    }
}

/// Mutant: the rows of a literal of `array<array<i64>>` stay plain values.
#[test]
fn a_row_of_an_array_of_arrays_is_one_handle() {
    assert_cases(&[(
        "values_row_read",
        "fn score() -> i64 {\n let x: i64 = 1\n let m: array<array<i64>> = [[x, 2]]\n \
             let row: array<i64> = m[0]\n row[0] = 9\n let again: array<i64> = m[0]\n return again[0]\n}\n",
        &[],
        9,
    )]);
    assert_under_test(&[
        (
            "values_row_replaced",
            "fn score() -> i64 {\n let mut m: array<array<i64>> = [[1, 2]]\n m[0] = [3, 4]\n \
             let row: array<i64> = m[0]\n row[1] = 9\n return m[0][0] * 10 + m[0][1]\n}\n",
            &[],
            39,
        ),
        (
            "values_row_pushed",
            "fn score() -> i64 {\n let mut m: array<array<i64>> = [[1, 2]]\n m.push([3, 4])\n \
             let row: array<i64> = m[1]\n row[0] = 9\n return m[1][0]\n}\n",
            &[],
            9,
        ),
    ]);
}

/// Mutant: the imported modules of `mindc test` give no struct declarations.
#[test]
fn a_narrow_field_of_an_imported_struct_is_cut() {
    const LIB: &str = "pub struct S { x: u8, y: i64 }\n\
                       pub fn mk(v: i64) -> S { return S { x: v, y: 3 }; }\n";
    assert_under_test(&[
        (
            "values_imported_u8",
            "import lib_a;\nfn score() -> i64 { let s = lib_a.mk(300); return (s.x as i64) / 10 }\n",
            &[("lib_a", LIB)],
            4,
        ),
        (
            "values_local_struct_wins",
            "import lib_a;\nstruct S { x: i64 }\n\
             fn score() -> i64 { let s = S { x: 300 }; return s.x / 10 }\n",
            &[("lib_a", LIB)],
            30,
        ),
    ]);
}

/// Mutant: a float division by zero stops the test run.
#[test]
fn a_float_divided_by_zero_is_an_infinity() {
    assert_cases(&[(
        "values_float_by_zero",
        "fn score() -> i64 {\n let z: f64 = 0.0\n if 1.0 / z > 1.0 { return 1 }\n return 0\n}\n",
        &[],
        1,
    )]);
}

/// Mutants: the elements of an `f32` array keep 64 bits; a zero in a float array loses its sign.
#[test]
fn the_elements_of_a_float_array_have_the_declared_value() {
    assert_cases(&[
        (
            "values_f32_element",
            "fn score() -> i64 {\n let a: [f32; 2] = [0.1, 2.0]\n if (a[0] as f64) == 0.1 { return 2 }\n \
             return 1\n}\n",
            &[],
            1,
        ),
        (
            "values_negated_float_zero",
            "fn score() -> i64 {\n let a: [f64; 1] = [-0.0]\n let q: f64 = 1.0 / a[0]\n \
             if q < 0.0 { return 1 }\n return 2\n}\n",
            &[],
            1,
        ),
    ]);
}

/// `-0` is a whole number, so its float has no sign and the value is 2. A float array still gives
/// `-0.0` for it (known); until that is repaired the two engines have to say the same.
#[test]
fn a_negated_whole_zero_is_one_value_in_both_engines() {
    let main = "fn score() -> i64 {\n let a: [f64; 1] = [-0]\n let q: f64 = 1.0 / a[0]\n \
        if q < 0.0 { return 1 }\n return 2\n}\n";
    let gives = |value| eval_passes(&format!("whole_zero_{value}"), main, &[], value).0;
    let value = if gives(2) { 2 } else { 1 };
    assert!(gives(value), "neither 1 nor 2 under `mindc test`");
    assert_build("whole_zero", main, &[], value);
}

/// Mutant: a variant pattern matches by the spelling of the value alone.
#[test]
fn a_variant_pattern_matches_each_spelling_of_the_variant() {
    const LEFT: &str =
        "pub enum Kind { Slow, Fast, }\npub fn make() -> Kind { return Kind::Fast; }\n";
    assert_cases(&[
        (
            "values_imported_variant",
            "import left;\nenum Kind { Idle, Busy, }\nfn score() -> i64 {\n return match left.make() {\n \
             left.Kind.Slow => 10,\n left.Kind.Fast => 20,\n _ => 30,\n }\n}\n",
            &[("left", LEFT)],
            20,
        ),
        (
            "values_bare_variant",
            "enum Sh { Ci(i64), Sq(i64), Non }\nfn pick(c: Sh) -> i64 {\n \
             return match c { Ci(r) => r, Sq(a) => a * 10, Non => 7 }\n}\n\
             fn score() -> i64 {\n let v: i64 = pick(Sh::Ci(1)) * 1000 + pick(Sh::Sq(2)) * 10 + pick(Sh::Non)\n \
             if v == 1207 { return 1 }\n return 0\n}\n",
            &[],
            1,
        ),
    ]);
}

/// Mutant: an imported alias written by its bare name is not resolved.
#[test]
fn an_imported_alias_of_a_narrow_type_cuts_the_value() {
    const TYPES: &str = "pub type Byte = u8\n";
    assert_cases(&[
        (
            "values_imported_alias",
            "import types;\nfn score() -> i64 {\n let a: Byte = 200\n let b: Byte = 100\n \
             let c: Byte = a + b\n return c as i64\n}\n",
            &[("types", TYPES)],
            44,
        ),
        (
            "values_local_struct_of_the_alias_name",
            "import types;\nstruct Byte { n: i64 }\nfn score() -> i64 {\n let a: Byte = Byte { n: 300 }\n \
             return a.n / 10\n}\n",
            &[("types", TYPES)],
            30,
        ),
    ]);
}
