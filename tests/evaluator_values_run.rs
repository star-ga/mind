// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Values that `mindc test` and a compiled program give alike: a variant that has the name of a
//! function, the tag of a unit variant, a constant of a narrow width, a tensor condition and
//! the text of a `print` statement.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test evaluator_values_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, eval_passes};
use common::require_mindc;
use std::process::Command;

/// Red when a variant constructor calls the function of the same bare name.
#[test]
fn a_variant_is_not_the_function_of_its_name() {
    let main = "enum Shape { Circle(i64), Empty }
fn Circle(r: i64) -> i64 { return r * 3; }
fn score() -> i64 {
    let s = Shape::Circle(5);
    let built = match s { Shape::Circle(r) => r, _ => 0, };
    return built * 10 + Circle(5);
}
";
    assert_both("eval_values_variant_name", main, &[], 65);
}

/// Red when `as` keeps the enum value; the right neighbour compares variants.
#[test]
fn a_unit_variant_casts_to_its_tag() {
    let main = "enum Color { Red, Green, Blue }
fn score() -> i64 {
    let n: i64 = Color::Blue as i64;
    let small: u8 = Color::Green as u8;
    let same = if Color::Red == Color::Red { 1 } else { 0 };
    return n * 100 + (small as i64) * 10 + same;
}
";
    assert_both("eval_values_tag", main, &[], 211);
}

/// Red when the declared width of a constant is lost; the constants in range are the neighbours.
#[test]
fn a_constant_has_its_declared_width() {
    let main = "const K: u8 = 200 + 100;
const L: i8 = 200;
const CAST: i8 = 200 as i8;
const IN: u8 = 7;
const NEG: i32 = -3;
const WIDE: i64 = 200 + 100;
fn score() -> i64 {
    let k = if K as i64 == 44 { 1 } else { 0 };
    let l = if L as i64 == -56 && CAST == L { 2 } else { 0 };
    let within = if IN as i64 == 7 { 4 } else { 0 };
    let neg = if NEG as i64 == -3 { 8 } else { 0 };
    let wide = if WIDE == 300 { 16 } else { 0 };
    return k + l + within + neg + wide;
}
";
    assert_both("eval_values_const_width", main, &[], 31);
}

/// Red when an integer tensor divides as a float, and when a tensor comparison is always true.
/// The evaluator only: no compiled program has `tensor.ones`.
#[test]
fn tensor_elements_and_conditions_in_the_evaluator() {
    let main = "fn score() -> i64 {
    let t = tensor.ones(i32, (2, 3)) * 7 / 2;
    let whole = tensor.sum(t).item() as i64;
    let f = tensor.ones(f64, (2, 3));
    let mut hit: i64 = 0;
    if tensor.sum(f) == 5.0 { hit = hit + 1; }
    if tensor.sum(f) == 6.0 { hit = hit + 2; }
    let half = tensor.sum(tensor.ones(f64, (2, 3)) * 7.0 / 2.0).item() as i64;
    let read = (tensor.sum(f) == 6.0).item() as i64;
    return whole * 1000 + hit * 100 + half * 2 + read;
}
";
    let (passed, log) = eval_passes("eval_values_tensor", main, &[], 18_243);
    assert!(passed, "{log}");
}

/// Red when a `print` of a text ends its line in the evaluator.
#[test]
fn print_writes_the_same_text_as_a_compiled_program() {
    let main = "#[test]
fn shown() {
    print(\"é\");
    print('é');
    print(\"x=\", 5);
    print(7, 8);
}
";
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("shown.mind");
    std::fs::write(&file, main).expect("write");
    let out = Command::new(require_mindc())
        .args(["test", "--no-capture"])
        .arg(&file)
        .output()
        .expect("spawn mindc test");
    assert!(out.status.success());
    let printed = String::from_utf8_lossy(&out.stderr);
    assert!(printed.contains("é233\nx=5\n7\n8\n"), "{printed:?}");
}
