// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `match` on a variant that is written out in its head: the arms are those of its enum.
//!
//! Mutant: a written variant counts as an address, so that its enum is not compared.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test written_variant_arms_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_wrong_program};

/// A variant with values that is written out in the head of a `match` has its own enum, as a name
/// has. The arms of another enum gave the value of the arm at the same place.
#[test]
fn the_arms_of_another_enum_are_refused_for_a_written_variant() {
    let two = "enum EP { A(i64), B(i64) }\nenum EQ { B(i64), A(i64) }\n";
    let arms = "{ EP::A(n) => n, EP::B(n) => n + 100 }";
    let rows = [
        ("written", format!("return match EQ::A(10) {arms};")),
        (
            "in_parentheses",
            format!("return match (EQ::A(10)) {arms};"),
        ),
        (
            "by_a_name",
            format!("let q = EQ::A(10); return match q {arms};"),
        ),
        (
            "with_a_rest",
            "return match EQ::A(10) { EP::A(n) => n, _ => 1 };".to_string(),
        ),
        ("of_an_option", format!("return match Some(10) {arms};")),
    ];
    for (stem, body) in rows {
        let main = format!("{two}fn score() -> i64 {{ {body} }}");
        assert_wrong_program(&format!("written_variant_{stem}"), &main, &[], "E2001");
    }
    let record = "struct R { x: i64 }\nenum EP { A(R), N }\nenum EQ { N, A(R) }\n\
                  fn score() -> i64 { return match EQ::A(R { x: 10 }) { EP::A(r) => r.x, EP::N => 1 }; }";
    assert_wrong_program("written_variant_of_a_record", record, &[], "E2001");
    let main = format!(
        "{two}fn score() -> i64 {{ return match EQ::A(10) {{ Some(n) => n, None => 1 }}; }}"
    );
    assert_wrong_program("written_variant_option_arms", &main, &[], "E2008");
}

/// The twins: the same enum by its name, by an alias, bare, of another file,
/// and the built-in ones.
#[test]
fn a_written_variant_meets_the_arms_of_its_own_enum() {
    let own = "enum EQ { B(i64), A(i64) }\ntype Other = EQ;\n";
    let arms = "{ EQ::A(n) => n, EQ::B(n) => n + 100 }";
    let rows = [
        ("written", own, format!("return match EQ::A(10) {arms};")),
        (
            "in_parentheses",
            own,
            format!("return match (EQ::A(10)) {arms};"),
        ),
        (
            "alias_of_the_value",
            own,
            format!("return match Other::A(10) {arms};"),
        ),
        (
            "alias_of_the_arms",
            own,
            "return match EQ::A(10) { Other::A(n) => n, Other::B(n) => n + 100 };".to_string(),
        ),
        (
            "bare",
            own,
            "return match EQ::A(10) { A(n) => n, B(n) => n + 100 };".to_string(),
        ),
        (
            "inside_of_another",
            own,
            format!("return match Some(EQ::A(10)) {{ Some(e) => match e {arms}, None => 0 }};"),
        ),
        (
            "with_the_names_of_the_option",
            "enum E { None, Some(i64) }\n",
            "return match E::Some(10) { E::Some(n) => n, E::None => 1 };".to_string(),
        ),
        (
            "option",
            "",
            "return match Some(10) { Some(n) => n, None => 1 };".to_string(),
        ),
        (
            "result",
            "",
            "return match Ok(10) { Ok(n) => n, Err(e) => 1 };".to_string(),
        ),
    ];
    for (stem, head, body) in rows {
        let main = format!("{head}fn score() -> i64 {{ {body} }}");
        assert_both(&format!("own_variant_{stem}"), &main, &[], 10);
    }
    let far = [("far", "pub enum EQ { B(i64), A(i64) }\n")];
    let main = "import far;\nfn score() -> i64 { return match far.EQ::A(10) { \
                far.EQ::A(n) => n, far.EQ::B(n) => n + 100 }; }";
    assert_both("own_variant_of_another_file", main, &far, 10);
}
