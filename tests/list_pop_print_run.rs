// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `v.pop()` gives an element of the list, so a program prints it as it prints `v[0]`.
//!
//! The method ran and gave the right value, but the type of its result was not known: `print(n)`
//! behind `let n: i64 = v.pop();` was refused. Each row runs with `[]` and with `array<T>.new()`.
//!
//! Mutant that turns these tests red: `ELEMENT_METHODS` in `string_equality/members.rs` without
//! `pop` (each row that prints).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test list_pop_print_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_refused, can_build, printed_text};

/// The two empty lists of the element type `of`.
fn empty(of: &str) -> [(&'static str, String); 2] {
    [
        ("literal", "[]".to_string()),
        ("new", format!("array<{of}>.new()")),
    ]
}

/// The program that makes the list `v` of the element type `of` from `value`; its `score()` is 1.
fn program(of: &str, value: &str, body: &str) -> String {
    format!("fn score() -> i64 {{\nlet mut v: array<{of}> = {value};\n{body}\nreturn 1;\n}}\n")
}

/// The executables write `want` for each empty list.
fn assert_prints(name: &str, of: &str, body: &str, want: &str) {
    for (way, value) in empty(of) {
        let main = program(of, &value, body);
        if let Some(text) = printed_text(&format!("list_pop_{name}_{way}"), &main) {
            assert_eq!(text, want, "{main}");
        }
    }
}

#[test]
fn a_popped_number_is_printed() {
    let (one, two) = ("v.push(3);\n", "v.push(3);\nv.push(14);\n");
    for (name, pushes, body, want) in [
        ("name", one, "let n: i64 = v.pop();\nprint(n);", "3\n"),
        ("untyped", one, "let n = v.pop();\nprint(n);", "3\n"),
        ("call", one, "print(v.pop());", "3\n"),
        ("cast", one, "print(v.pop() as i64);", "3\n"),
        ("two", two, "print(v.pop());\nprint(v.pop());", "14\n3\n"),
        ("count", two, "print(v.pop());\nprint(v.len());", "14\n1\n"),
        ("rest", two, "print(v.pop());\nprint(v[0]);", "14\n3\n"),
        (
            "last",
            one,
            "print(v.pop());\nprint(v.len());\nprint(v.pop());",
            "3\n0\n0\n",
        ),
        (
            "again",
            one,
            "let n: i64 = v.pop();\nv.push(n + 4);\nprint(v.pop());",
            "7\n",
        ),
        (
            "all",
            two,
            "while v.len() > 0 { print(v.pop()); }",
            "14\n3\n",
        ),
    ] {
        assert_prints(name, "i64", &format!("{pushes}{body}"), want);
    }
}

#[test]
fn a_popped_text_is_printed_and_compared_as_text() {
    let pushes = "v.push(\"ab\");\nv.push(\"cd\");\n";
    for (name, body, want) in [
        (
            "text_name",
            "let s: string = v.pop();\nprint(s);\nprint(v.len());",
            "cd1\n",
        ),
        // `print` of a text writes no line end.
        ("text_call", "print(v.pop());\nprint(v.pop());", "cdab"),
        (
            "text_equal",
            "if v.pop() == \"cd\" { print(7); } else { print(8); }",
            "7\n",
        ),
    ] {
        assert_prints(name, "string", &format!("{pushes}{body}"), want);
    }
}

/// The address of the text would be printed as a number.
#[test]
fn a_text_in_a_list_of_numbers_stays_refused() {
    if !can_build() {
        return;
    }
    for (name, body) in [
        ("stored", "v.push(\"ab\");\nprint(v.pop());"),
        (
            "stored_name",
            "v.push(\"ab\");\nlet n: i64 = v.pop();\nprint(n);",
        ),
        (
            "stored_beside",
            "v.push(3);\nv.push(\"ab\");\nlet n = v.pop();\nprint(n);",
        ),
    ] {
        for (way, value) in empty("i64") {
            let main = program("i64", &value, body);
            // The check refuses the store itself, before the print could show an address.
            let held = "cannot hold this value of type `string`";
            assert_refused(&format!("list_pop_{name}_{way}"), &main, &[], &[held]);
        }
    }
}
