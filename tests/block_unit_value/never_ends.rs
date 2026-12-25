// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An arm that stops the process comes to no end, so it takes no part in the value of its form:
//! `exit`, `_exit` and `abort` of C, `std.posix._exit` and `assert` of `false`. A function of
//! the program with such a name is a plain function. A function of the program of which no
//! path comes back stops as they do.
//!
//! Faults that turn a row red: no `stops` in `walk/calls.rs` (each right row), no test of the
//! declaration there (`own_exit`), each `assert` taken as a stop (`assert_true`), a `return`
//! or a `?` not taken as a way back (`die_returns`, `die_asks`).

use super::{TARGET, all_ok, all_run, refused, runs};
use crate::common::legs;

const C: &str = "extern \"C\" { fn exit(c: i32); fn abort(); }\n";

const RIGHT: &[(&str, &str)] = &[
    ("exit", "return match p { 4 => 4, _ => { exit(1); } };"),
    (
        "exit_with_no_block",
        "return match p { 4 => 4, _ => exit(1) };",
    ),
    (
        "else_exit",
        "let x: i64 = if p < 9 { 4 } else { exit(1); };\n    return x;",
    ),
    (
        "print_then_exit",
        "let x: i64 = if p < 9 { 4 } else { print(77); exit(1); };\n    return x;",
    ),
    (
        "abort",
        "let x: i64 = if p < 9 { 4 } else { abort(); };\n    return x;",
    ),
    (
        "assert_false",
        "let x: i64 = if p < 9 { 4 } else { assert false; };\n    return x;",
    ),
    (
        "assert_false_with_words",
        "let x: i64 = if p < 9 { 4 } else { assert(false, \"no\"); };\n    return x;",
    ),
];

fn program(items: &str, body: &str) -> String {
    format!("{items}fn run() -> i64 {{\n    let p: i64 = 4;\n    {body}\n}}\n")
}

#[test]
fn an_arm_that_stops_has_every_type() {
    let row = |(name, body): &(&str, &str)| runs(&format!("stop_{name}"), &program(C, body), 4);
    all_ok(RIGHT.iter().map(row).collect());
    let closure =
        "let f = |p; v: i64| -> i64 { if v > 1 { return v; } abort(); };\n    return f(4);";
    let all = RIGHT.iter().map(|(_, body)| *body).chain([closure]);
    let bodies: Vec<(String, i64)> = all.map(|body| (body.to_string(), 4)).collect();
    all_run("stops", C, "    let p: i64 = 4;\n", &bodies);
}

/// The stop is taken: the status is the one of the call.
#[test]
fn the_stop_is_still_taken() {
    let body = "let x: i64 = if p > 9 { 4 } else { exit(7); };\n    return x;";
    let src = format!(
        "{}fn main() -> i64 {{\n    return run();\n}}\n",
        program(C, body)
    );
    if let Some(code) = legs::mlir_exit(TARGET, "stop_taken", &src) {
        assert_eq!(code, 7);
    }
}

#[test]
fn std_posix_exit_stops() {
    for (stem, call) in [
        ("posix_exit", "_exit"),
        ("posix_exit_by_name", "posix._exit"),
    ] {
        let body = format!("let x: i64 = if p < 9 {{ 4 }} else {{ {call}(1); }};\n    return x;");
        let src = format!(
            "import std.posix;\n{}fn main() -> i64 {{\n    return run();\n}}\n",
            program("", &body)
        );
        if let Some(code) = legs::mlir_exit(TARGET, stem, &src) {
            assert_eq!(code, 4, "{stem}");
        }
    }
}

#[test]
fn a_call_that_returns_is_no_stop() {
    let own = "fn exit(c: i64) { print(c); }\n";
    all_ok(vec![
        refused(
            "own_exit",
            &program(
                own,
                "let x: i64 = ~if p > 9 { 4 } else { exit(1); };\n    return x;",
            ),
        ),
        refused(
            "assert_true",
            &program(
                C,
                "let x: i64 = ~if p > 9 { 4 } else { assert true; };\n    return x;",
            ),
        ),
        refused(
            "stop_in_one_branch",
            &program(
                C,
                "let x: i64 = ~if p > 9 { 4 } else { if p > 1 { exit(1); } };\n    return x;",
            ),
        ),
    ]);
}

/// A function of which no path comes back stops as `exit` does, also through a second one.
#[test]
fn a_function_that_always_stops_is_a_stop() {
    let items = format!("{C}fn die() {{ exit(1); }}\nfn die_again() {{ die(); }}\n");
    let row = |call: &str| format!("return match p {{ 4 => 4, _ => {{ {call}(); }} }};");
    all_ok(vec![
        runs("stop_own", &program(&items, &row("die")), 4),
        runs("stop_own_twice", &program(&items, &row("die_again")), 4),
    ]);
}

/// A way back, or a way that the walk does not know, leaves the call a call.
#[test]
fn a_function_that_can_come_back_is_no_stop() {
    let row = |name: &str, die: &str| {
        let body = "return ~match p { 4 => 4, _ => { die(p); } };";
        refused(name, &program(&format!("{C}{die}\n"), body))
    };
    all_ok(vec![
        row(
            "die_returns",
            "fn die(c: i64) { if c > 9 { return; } exit(1); }",
        ),
        row(
            "die_under_a_condition",
            "fn die(c: i64) { if c > 9 { exit(1); } }",
        ),
        row("die_on_a_cycle", "fn die(c: i64) { die(c + 1); }"),
        row(
            "die_asks",
            "fn bad(c: i64) -> Result<i64, i64> { return Err(c); }\n\
             fn die(c: i64) -> Result<i64, i64> { let v: i64 = bad(c)?; print(v); exit(1); }",
        ),
    ]);
}
