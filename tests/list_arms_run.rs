// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A list literal that gives the value of an arm or a branch beside a list is that list.
//!
//! It was built as a value on the stack and then read as the handle of a list: the check and
//! `mindc test` took the program, and the build ended with a signal.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test list_arms_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

const T: &str = "list_arms_run";

const ITEMS: &str = "fn head(x: array<i64>) -> i64 { return x[0] * 10 + x.len() }
fn made() -> array<i64> { return [5] }
struct Bag { xs: array<i64> }
";

const NAMES: &str =
    "let a: array<i64> = [3, 4]\n let b: array<i64> = [5]\n let c = 2\n let o = Bag { xs: a }\n";

/// An expression that gives the list `[7]` while `c` is 2.
const ARMS: &[(&str, &str)] = &[
    ("of_an_if", "if c == 1 { a } else { [7] }"),
    ("of_a_match", "match c { 1 => a, _ => [7] }"),
    ("of_the_first_arm", "match c { 2 => [7], _ => a }"),
    ("in_a_block", "if c == 1 { a } else { { [7] } }"),
    (
        "in_a_nested_match",
        "match c { 1 => a, _ => match c { 2 => [7], _ => b } }",
    ),
    (
        "in_a_match_of_an_if",
        "if c == 1 { a } else { match c { 2 => [7], _ => b } }",
    ),
    ("beside_a_call", "match c { 1 => made(), _ => [7] }"),
    ("beside_a_field", "if c == 1 { o.xs } else { [7] }"),
];

fn right() -> Vec<(String, String)> {
    let mut all = Vec::new();
    for (name, value) in ARMS {
        let lets = [
            ("let", format!("let r = {value}\n return head(r);")),
            (
                "typed",
                format!("let r: array<i64> = {value}\n return r[0] * 10 + r.len();"),
            ),
            ("argument", format!("return head({value});")),
        ];
        for (place, body) in lets {
            let source = format!("{ITEMS}fn score() -> i64 {{\n {NAMES} {body}\n}}\n");
            all.push((format!("{name}_{place}"), source));
        }
    }
    let pick = "fn pick(c: i64, a: array<i64>) -> array<i64> { if c == 1 { a } else { [7] } }\n";
    let rest = [
        (
            "of_a_result",
            "let a: array<i64> = [3, 4]\n return head(pick(2, a));",
        ),
        (
            "two_literals_with_a_written_type",
            "let c = 2\n let r: array<i64> = match c { 1 => [3], _ => [7] }\n return head(r);",
        ),
        (
            "cut_to_the_element",
            "let a: array<u8> = [3]\n let c = 2\n let r: array<u8> = if c == 1 { a } else { [263] }\n \
             return (r[0] as i64) * 10 + r.len();",
        ),
        (
            "cast_to_the_element",
            "let a: array<u8> = [3]\n let c = 2\n let r: array<u8> = if c == 1 { a } else { [263 as u8] }\n \
             return (r[0] as i64) * 10 + r.len();",
        ),
        (
            "rows",
            "let a: array<array<i64>> = [[3]]\n let c = 2\n \
             let r: array<array<i64>> = match c { 1 => a, _ => [[7]] }\n return r[0][0] * 10 + r.len();",
        ),
    ];
    for (name, body) in rest {
        let source = format!("{ITEMS}{pick}fn score() -> i64 {{\n {body}\n}}\n");
        all.push((name.to_string(), source));
    }
    all
}

#[test]
fn a_list_literal_in_an_arm_is_that_list() {
    let mut wrong = Vec::new();
    for (name, source) in right() {
        let built = format!(
            "{source}fn main() -> i64 {{ if score() == 71 {{ return 1; }}\n return 2; }}\n"
        );
        match legs::mlir_exit(T, &name, &built) {
            Some(status) if status != 1 => wrong.push(format!("{name}: the build gives {status}")),
            _ => {}
        }
        let test = format!("{source}#[test]\nfn t() {{ assert score() == 71; }}\n");
        let (rc, out) = legs::eval_test(T, &name, &test);
        if rc != 0 || !out.contains("1 passed; 0 failed") {
            wrong.push(format!("{name}: test {out}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Beside the name of a literal of constants of the same length, the literal stays a value.
#[test]
fn a_literal_of_constants_beside_an_arm_keeps_its_value() {
    let source = "fn score() -> i64 { let a = [3]\n let b = a\n let c = 2\n \
                  let r = if c == 1 { b } else { [7] }\n return r[0] * 10 + 1; }\n\
                  fn main() -> i64 { if score() == 71 { return 1; }\n return 2; }\n";
    if let Some(status) = legs::mlir_exit(T, "constants", source) {
        assert_eq!(status, 1);
    }
}

/// An arm as the result of a function stays refused by its name.
#[test]
fn a_literal_arm_as_a_result_stays_refused() {
    let source = format!(
        "{ITEMS}fn pick(c: i64, a: array<i64>) -> array<i64> {{ match c {{ 1 => a, _ => [7] }} }}\n"
    );
    let (rc, out) = legs::check(T, "match_result", &source);
    assert!(rc != 0 && out.contains("E2032"), "{rc}: {out}");
}
