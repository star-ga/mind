// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A text beside a number. A string runs as the address of its record, so `quantity * price` with
//! `quantity = "5"` gave an address times 13, another number at each run. An operator on numbers
//! refuses a string by name; `s + 8` stays the address of a part of the record.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test text_beside_number_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, assert_wrong_program, check};

const DECLS: &str = "import std.string;\nimport std.bignum;\nimport std.bignum_text;\n\
    struct O { n: String }\nfn own(q: String) -> String { return q; }\n\
    fn first(a: i64) -> Option<i64> { if a < 0 { return Some(2); } return None; }\n\
    fn twice<T>(a: T) -> T { return a + a; }\n";

/// The start of each body.
const Q: &str = "let q: String = \"5\"; let r: String = \"3\"; let n: i64 = 13;";

const SAID: &str = "takes numbers and not a text";

fn refused(stem: &str, body: &str, said: &str) {
    let main = format!("{DECLS}fn score() -> i64 {{ {Q} {body} }}");
    assert_wrong_program(stem, &main, &[], said);
}

#[test]
fn an_operator_on_numbers_refuses_a_text() {
    for (at, expr) in [
        "q * n", "n * q", "q / 2", "q % 7", "q & 7", "q | 7", "q ^ 7", "q << 1", "q >> 1", "-q",
        "~q", "q * r", "q - r", "(q) * 2", "1 << q",
    ]
    .iter()
    .enumerate()
    {
        refused(&format!("number_{at}"), &format!("return {expr};"), SAID);
    }
    for (at, expr) in ["q < n", "q <= 13", "q > n", "q >= 13", "n < q", "4 > q"]
        .iter()
        .enumerate()
    {
        let body = format!("if {expr} {{ return 1; }} return 0;");
        refused(&format!("order_{at}"), &body, SAID);
    }
}

/// Where the text comes from does not matter, and a store of the refused value hides nothing.
#[test]
fn each_way_to_a_text_is_seen() {
    for (stem, body) in [
        ("field", "let o = O { n: \"5\" }; return o.n * 2;"),
        (
            "element",
            "let v: array<String> = [\"5\", \"6\"]; return v[0] * 2;",
        ),
        ("result", "return own(q) * 2;"),
        ("plain", "let p = \"5\"; return p * 2;"),
        ("moved", "let mut p = \"5\"; p = p * 2; return 1;"),
        ("moved_bits", "let mut p = \"5\"; p = p << 1; return 1;"),
        (
            "moved_typed",
            "let mut p: String = \"5\"; p = p * 2; return 1;",
        ),
        ("moved_minus", "let mut p = \"5\"; p = -p; return 1;"),
    ] {
        refused(stem, body, SAID);
    }
    refused(
        "option",
        "let i = first(5); return i + 0;",
        "an `Option` or a `Result`",
    );
}

/// The message has the code, the place and the way to write it.
#[test]
fn the_message_says_what_to_write() {
    let main = format!("{DECLS}fn score() -> i64 {{\n    {Q}\n    return q * n;\n}}");
    let (status, log) = check("message", &main, &[]);
    assert_ne!(status, 0, "{log}");
    let at = DECLS.lines().count() + 3;
    for part in [
        "E2005",
        &format!("main.mind:{at}:"),
        "to repeat one, join it in a loop",
    ] {
        assert!(log.contains(part), "{part:?} is absent\n{log}");
    }
}

/// `+` and `-` give the address of a part: a print of it away from `main` is a warning.
#[test]
fn a_print_of_the_address_of_a_part_warns_outside_main() {
    for (stem, body) in [
        ("shown", "print(q + 1); return 1;"),
        ("shown_right", "print(1 + q); return 1;"),
        ("shown_minus", "print(q - 1); return 1;"),
        ("shown_name", "let p = q + 1; print(p); return 1;"),
        ("shown_typed", "let p: i64 = q + 1; print(p); return 1;"),
    ] {
        let main = format!("{DECLS}fn score() -> i64 {{ {Q} {body} }}");
        let (status, log) = check(stem, &main, &[]);
        assert_eq!(status, 0, "{stem}: {log}");
        assert!(log.contains("value_change"), "{stem}: {log}");
        assert_build(stem, &main, &[], 1);
    }
}

/// Each of these gave the right value and stays: `score()` is 1 when every row has its value, else
/// 10 and the place of the first wrong row.
#[test]
fn an_address_that_is_used_as_one_stays() {
    let order = |expr: &str| format!("if {expr} {{ return 1; }} return 0;");
    let (mut main, mut calls) = (DECLS.to_string(), String::new());
    for (at, (body, value)) in [
        ("return __mind_load_i64(q + 8);".to_string(), 1),
        ("return __mind_load_i64(8 + q);".to_string(), 1),
        ("let p: i64 = q + 8; return __mind_load_i64(p);".into(), 1),
        ("let p = q + 8; return p - q;".to_string(), 8),
        ("let p = q + 8; return p - 8 - q;".to_string(), 0),
        (order("q > 0"), 1),
        (order("0 < q"), 1),
        (order("q <= 0"), 0),
        (order("q == 0"), 0),
        (order("q != r"), 1),
        (
            "let p = q + 8; if p < q + 16 { return 1; } return 0;".into(),
            1,
        ),
        (
            "let h: i64 = q as i64; if q as i64 >= h { return 1; } return 0;".into(),
            1,
        ),
        ("return (q as i64) * 2 - (q as i64) - (q as i64);".into(), 0),
        // The number of the text, read in each of these ways.
        ("return string_len(q) * n;".into(), 13),
        ("return (string_get_byte(q, 0) - 48) * n;".into(), 5 * 13),
        ("return big_to_i64(big_parse(q).value) * n;".into(), 5 * 13),
        // One body for a number and for a text.
        ("return twice(5) * 2;".to_string(), 5 * 2 * 2),
    ]
    .iter()
    .enumerate()
    {
        main += &format!("fn r{at}() -> i64 {{ {Q} {body} }}\n");
        calls += &format!("if r{at}() != {value} {{ return {}; }}\n", at + 10);
    }
    main += &format!("fn score() -> i64 {{\n{calls}return 1;\n}}\n");
    assert_build("text_kept", &main, &[], 1);
}
