// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A dropped value, a loop at the end, and a `return` that gives nothing.

use super::common::legs::check;
use super::{END, T, refused, right};

/// The other forms of an open end, `main` among them.
#[test]
fn a_dropped_value_and_a_loop_at_the_end_are_open_ends() {
    for (stem, f) in [
        ("semicolon", "fn f(a: i64) -> i64 { a + 3; }"),
        ("value_if", "fn f(a: i64) -> i64 { if a > 0 { 3 } }"),
        (
            "two_sided",
            "fn f(a: i64) -> i64 { if a > 0 { return 1; } if a <= 0 { return 2; } }",
        ),
        (
            "loop_with_a_return",
            "fn f(a: i64) -> i64 { let mut y = 0; while y <= a { if y == a { return y; } y = y + 1; } }",
        ),
    ] {
        let src = format!("{f}\nfn main() -> i64 {{ return f(5); }}\n");
        refused(stem, &src, "E2001", END);
    }
    let end = "fn main() -> i64 { let mut a = 1; a = 2; }\n";
    let (status, said) = check(T, "main_end", end);
    assert!(status != 0 && said.contains(END), "main_end: check\n{said}");
}

/// `return;` in a function with a result type is refused at its place; without one it is right.
#[test]
fn a_return_without_a_value_needs_a_function_without_a_result() {
    let f = "fn f(n: i64) -> i64 { if n > 5 { return; } return n; }\n";
    let src = format!("{f}fn main() -> i64 {{ return f(4); }}\n");
    refused("bare_return", &src, "E2001", "this `return` gives no value");
    let src = "fn f(n: i64) { if n > 5 { return; } print(n); }\n\
               fn main() -> i64 { f(9); return 4; }\n";
    right("bare_return_twin", src, 4);
}
