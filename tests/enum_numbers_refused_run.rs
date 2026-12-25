// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A variant number that an enum cannot have is refused by every command, and the native back end,
//! which has no cast of an enum value, refuses the cast by name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test enum_numbers_refused_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    assert_native_equal_or_refused, assert_native_refused, assert_wrong_program,
};

#[test]
fn a_wrong_number_is_refused_by_every_command() {
    let cast = "fn score() -> i64 { return E::A as i64; }";
    for (stem, decl, code) in [
        ("twice", "enum E { A = 1, B = 1 }", "E2720"),
        ("range", "enum E { A = 18446744073709551615 }", "E2408"),
        ("name", "const Z: i64 = 4;\nenum E { A = Z }", "E1101"),
    ] {
        assert_wrong_program(stem, &format!("{decl}\n{cast}"), &[], code);
    }
}

/// The native back end has no cast of an enum value: it refuses each one by name.
#[test]
fn the_native_back_end_refuses_the_cast() {
    let decl = "enum E { A = 5, B = 9 }";
    let direct = format!("{decl}\nfn score() -> i64 {{ return E::B as i64; }}");
    assert_native_refused("native_direct", &direct, "error[backend-native]");
    for (stem, body) in [
        ("native_let", "let e = E::B; let x: i64 = e as i64;"),
        ("native_typed", "let e: E = E::B; let x: i64 = e as i64;"),
        ("native_plain", "let x: i64 = E::B as i64;"),
    ] {
        let score = "if x == 9 { return 1; } return 0;";
        let main = format!("{decl}\nfn score() -> i64 {{ {body} {score} }}");
        assert_native_equal_or_refused(stem, &main, &[]);
    }
}
