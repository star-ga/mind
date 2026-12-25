// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An empty record `E { }` in the head of `if`, `while`, `for` and `match`.
//!
//! A name before `{` ends the head. The record is read where the text goes on with what no
//! statement begins with (`E { }.k()`), and in the brackets of a call, an index, a list or a
//! record, which the head does not reach into. `if e == E { } { … }` has two readings, so the
//! parser refuses it and names both ways to write it. The trees of each spelling of a name are in
//! `surface_profile_refusals.rs`. Each value is the one that 0.10.6 gives; `as_body`, with a
//! statement in its second braces, is a program that 0.10.6 refused.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::legs;

const TARGET: &str = "record_in_a_head";
const PRELUDE: &str = "struct E { }\nstruct W { e: E, n: i64 }\nenum C { Red, Blue }\n\
    trait Key { fn k(self) -> i64 }\nimpl Key for E { fn k(self) -> i64 { return 7; } }\n\
    fn seven(e: E) -> i64 { return 7; }\n";

fn source(body: &str) -> String {
    format!("{PRELUDE}fn main() -> i64 {{ {body} }}\n")
}

fn row(stem: &str, src: &str, want: i32) {
    let (rc, out) = legs::check(TARGET, stem, src);
    assert_eq!(rc, 0, "{stem}: mindc check refused the program:\n{out}");
    if let Some(code) = legs::mlir_exit(TARGET, stem, src) {
        assert_eq!(code, want, "{stem}: MLIR executable value");
    }
}

fn refused(stem: &str, body: &str, needle: &str) {
    let (rc, out) = legs::check(TARGET, stem, &source(body));
    assert_eq!(rc, 1, "{stem}: want a refusal with status 1:\n{out}");
    assert!(out.contains(needle), "{stem}: no `{needle}` in:\n{out}");
}

#[test]
fn a_record_that_the_head_goes_on_behind() {
    for (stem, body, want) in [
        ("if", "if E { }.k() == 7 { return 11; } return 12;", 11),
        (
            "while",
            "let mut s: i64 = 0; while s < E { }.k() { s = s + 1; } return s;",
            7,
        ),
        (
            "for",
            "let mut s: i64 = 0; for i in 0..E { }.k() { s = s + 1; } return s;",
            7,
        ),
        (
            "match",
            "match E { } { _ => { return 11; } } return 12;",
            11,
        ),
        (
            "and",
            "let e = E { }; let n: i64 = 1; if e == E { } && n == 1 { return 11; } return 12;",
            11,
        ),
        ("plus", "if E { } + 1 > 0 { return 11; } return 12;", 11),
        (
            "remainder",
            "if E { } % 1 == 0 { return 11; } return 12;",
            11,
        ),
        (
            "variant",
            "match C::Red { } { _ => { return 11; } } return 12;",
            11,
        ),
    ] {
        row(stem, &source(body), want);
    }
}

#[test]
fn a_record_in_the_brackets_of_a_head() {
    for (stem, body, want) in [
        (
            "argument",
            "if seven(E { }) == 7 { return 11; } return 12;",
            11,
        ),
        (
            "field",
            "if W { e: E { }, n: 5 }.n == 5 { return 11; } return 12;",
            11,
        ),
        (
            "index",
            "let a: [i64; 3] = [4, 5, 6]; if a[E { }.k() - 6] == 5 { return 11; } return 12;",
            11,
        ),
        (
            "list",
            "let mut s: i64 = 0; for x in [E { }.k(), 5] { s = s + x; } return s;",
            12,
        ),
        (
            "parentheses",
            "let e = E { }; if e == (E { }) { return 11; } return 12;",
            11,
        ),
    ] {
        row(stem, &source(body), want);
    }
}

#[test]
fn a_name_before_two_braces_is_refused() {
    for (stem, head, name) in [
        ("two_record", "if e == E { }", "E"),
        ("two_variable", "if b { }", "b"),
        ("two_variant", "if c == C::Red { }", "C::Red"),
        ("two_lines", "while b {\n}\n", "b"),
    ] {
        let lets = "let e = E { }; let b: bool = false; let c = C::Red;";
        let needle = format!("`({name} {{ }})` is a record, `({name}) {{ }}` is an empty body");
        refused(
            stem,
            &format!("{lets} {head} {{ return 11; }} return 12;"),
            &needle,
        );
    }
    // Both ways to write it: the block behind an empty body always runs.
    for (stem, body, want) in [
        (
            "as_record",
            "let e = E { }; if e == (E { }) { return 11; } return 12;",
            11,
        ),
        (
            "as_body",
            "let b: bool = false; if (b) { } { return 11; } return 12;",
            11,
        ),
        ("next_line", "let b: bool = true; if b\n{ }\n-5 + 16", 11),
    ] {
        row(stem, &source(body), want);
    }
}

#[test]
fn a_name_with_a_value_beside_the_struct_keeps_it() {
    let konst = "struct K { }\nconst K: i64 = 3;\nfn main() -> i64 { return K; }\n";
    row("constant", konst, 3);
    let variant = "struct B { }\nenum T { A, B }\n\
        fn main() -> i64 { let t: T = B; if t == T::B { return 5; } return 6; }\n";
    row("bare_variant", variant, 5);
    let local = "struct u { }\nfn main() -> i64 { let u: i64 = 9; return u; }\n";
    row("local", local, 9);
}
