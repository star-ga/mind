// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name in a loop body that hides a variable of the loop, before `break` or `continue`, in the
//! MLIR executable and in `mindc test`.
//!
//! `break` and `continue` hand the variables of the loop on by name. Before, the build gave the
//! outer variable the value of the hiding name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test loop_shadow_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::assert_both;

/// `s` is 0 before the loop and gets the odd numbers up to 5 or the numbers before the exit.
#[test]
fn a_hiding_name_does_not_reach_the_variable_of_the_loop() {
    // Mutant: leave the name of the hiding `let` as it is (`hides` gives false).
    let rows = [
        (
            "continue",
            "if i % 2 == 0 { let s: i64 = 1000; continue; } s = s + i;",
            9,
        ),
        (
            "break",
            "if i == 3 { let s: i64 = 77; break; } s = s + i;",
            3,
        ),
        (
            "used",
            "if i == 3 { let s: i64 = 77; i = i + s - 77; continue; } s = s + i;",
            18,
        ),
        (
            "hidden_twice",
            "if i == 3 { let s = 7; let s = s + 1; if s == 8 { break; } } s = s + i;",
            3,
        ),
        (
            "assigned",
            "if i == 3 { let mut s = 7; s = s + 1; if s == 8 { break; } } s = s + i;",
            3,
        ),
        (
            "after_a_store",
            "if i == 3 { s = s + 10; let s: i64 = 77; break; } s = s + i;",
            13,
        ),
        (
            "from_itself",
            "if i == 3 { let s = s + 70; if s == 73 { break; } } s = s + i;",
            3,
        ),
        (
            "in_the_body",
            "s = s + i; let s = 500; if i == 3 { continue; } if s != 500 { break; }",
            21,
        ),
        (
            "deeper",
            "if i > 2 { if i == 3 { let s = 5; if s == 5 { continue; } } } s = s + i;",
            18,
        ),
        (
            "in_a_block",
            "{ let s = 40; if i == 3 { break; } } s = s + i;",
            3,
        ),
        (
            "tuple",
            "if i == 3 { let (s, t) = (70, 7); if s + t == 77 { break; } } s = s + i;",
            3,
        ),
        (
            "in_an_else",
            "if i != 3 { s = s + i; } else { let s = 60; if s == 60 { break; } }",
            3,
        ),
        (
            "in_a_value",
            "let k = if i == 3 { let s = 60; if s > 0 { break; } s } else { i }; s = s + k;",
            3,
        ),
        (
            "pattern",
            "match i { 3 => { break; }, _ => { s = s + i; } }",
            3,
        ),
        (
            "pattern_name",
            "match i { s => { if s == 3 { break; } } } s = s + i;",
            3,
        ),
        (
            "inner_loop",
            "let mut j = 0; while j < 2 { j = j + 1; let s = 9; if s == 9 { continue; } } s = s + i;",
            21,
        ),
        (
            "inner_hides",
            "if i == 3 { let mut s = 0; let mut j = 0; while j < 3 { j = j + 1; if j == 2 { continue; } s = s + j; } if s == 4 { break; } } s = s + i;",
            3,
        ),
        (
            "unrelated",
            "if i == 3 { let t = 60; if t == 60 { break; } } s = s + i;",
            3,
        ),
    ];
    for (name, body, want) in rows {
        let main = format!(
            "fn score() -> i64 {{ let mut s: i64 = 0; let mut i: i64 = 0; \
             while i < 6 {{ i = i + 1; {body} }} return s; }}"
        );
        assert_both(&format!("hidden_{name}"), &main, &[], want);
    }
}

#[test]
fn the_same_rule_holds_in_a_for_loop_and_for_a_parameter() {
    // Mutant: rename only in the body of a `while`, or only a local variable.
    let rows = [
        (
            "for",
            "for i in 1..7 { if i == 3 { let s = 70; if s > 0 { continue; } } s = s + i; }",
            18,
        ),
        (
            "for_break",
            "for i in 1..7 { if i == 3 { let s = 70; if s > 0 { break; } } s = s + i; }",
            3,
        ),
        (
            "narrow",
            "for i in 1..7 { if i == 3 { let s: u8 = 70; if s > 0 { break; } } s = s + i; }",
            3,
        ),
    ];
    for (name, body, want) in rows {
        let main = format!(
            "fn sum(s0: i64) -> i64 {{ let mut s = s0; {body} return s; }} \
             fn score() -> i64 {{ return sum(0); }}"
        );
        assert_both(&format!("hidden_{name}"), &main, &[], want);
    }
}
