// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The ways to write a divisor, at each signed width: a literal, a parameter, a constant, a call,
//! and the two compound assignments. The dividend comes from memory. Then two operands of
//! different widths, the interactive prompt and an element of a tensor.

use super::*;

/// The rows, the first of them with the number `first`.
pub(super) fn rows(first: usize) -> Vec<Row> {
    let mut rows = Vec::new();
    for (ty, width) in [
        ("i8", 8),
        ("i16", 16),
        ("i32", 32),
        ("i64", 64),
        ("isize", 64),
    ] {
        let least = -(1i128 << (width - 1));
        for op in ['/', '%'] {
            for (a, b) in [(least, -1), (7, -1), (least, 0)] {
                for form in ["literal", "parameter", "constant", "call", "compound"] {
                    let at = first + rows.len();
                    let (left, right) = (format!("({} + k) as {ty}", bits(a)), typed(b));
                    let (item, body) = match form {
                        "literal" => (
                            String::new(),
                            format!("let a: {ty} = {left}; let q: {ty} = a {op} {right};"),
                        ),
                        "parameter" => (
                            format!("fn p{at}(a: {ty}, b: {ty}) -> {ty} {{ return a {op} b; }}\n"),
                            format!("let q: {ty} = p{at}({left}, ({right} + k) as {ty});"),
                        ),
                        "constant" => (
                            format!("const C{at}: {ty} = {right};\n"),
                            format!("let a: {ty} = {left}; let q: {ty} = a {op} C{at};"),
                        ),
                        "call" => (
                            format!("fn n{at}(v: i64) -> {ty} {{ return v as {ty}; }}\n"),
                            format!(
                                "let a: {ty} = {left}; let q: {ty} = a {op} n{at}({right} + k);"
                            ),
                        ),
                        _ => (
                            String::new(),
                            format!(
                                "let mut q: {ty} = {left}; let b: {ty} = ({right} + k) as {ty}; \
                                 q {op}= b;"
                            ),
                        ),
                    };
                    rows.push(Row {
                        name: format!("{ty} {a} {op} {b}, {form}"),
                        source: format!(
                            "{item}fn r{at}(k: i64) -> i64 {{ {body} return q as i64; }}\n"
                        ),
                        want: wanted(op, a, b, width, true),
                    });
                }
            }
        }
    }
    rows.extend(mixed(first + rows.len()));
    rows
}

/// An `i64` by a narrow value and a narrow value by an `i64`: the division is one of `i64`, so the
/// least `i8` by -1 is 128, and only the least `i64` wraps.
fn mixed(first: usize) -> Vec<Row> {
    let mut rows = Vec::new();
    for (ty, width) in [("i8", 8), ("i16", 16), ("i32", 32)] {
        let least = -(1i128 << (width - 1));
        let wide = i128::from(i64::MIN);
        for op in ['/', '%'] {
            for (left, a, right, b) in [
                ("i64", wide, ty, -1),
                ("i64", wide, ty, 0),
                ("i64", 7, ty, -2),
                (ty, least, "i64", -1),
                (ty, least, "i64", 0),
            ] {
                let at = first + rows.len();
                let (x, y) = (typed(a), typed(b));
                rows.push(Row {
                    name: format!("{left} {a} {op} {right} {b}"),
                    source: format!(
                        "fn r{at}(k: i64) -> i64 {{ let a: {left} = ({x} + k) as {left}; \
                         let b: {right} = ({y} + k) as {right}; let q: i64 = a {op} b; return q; }}\n"
                    ),
                    want: wanted(op, a, b, 64, true),
                });
            }
        }
    }
    rows
}

/// The prompt gives the value of `MIN / -1`; a zero divisor is the error, and the prompt goes on.
#[test]
fn the_interactive_prompt() {
    use std::io::Write;
    use std::process::Stdio;
    let session = "let a = 0 - 9223372036854775807 - 1;\na / (0 - 1)\na % (0 - 1) + 41\n\
                   7 / 0\n7 % 0\n5 + 5\n:quit\n";
    let mut child = Command::new(common::mind_bin())
        .arg("repl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mind repl");
    let mut lines = child.stdin.take().expect("stdin");
    lines.write_all(session.as_bytes()).expect("write");
    drop(lines);
    let ran = child.wait_with_output().expect("wait");
    let shown = String::from_utf8_lossy(&ran.stdout).to_string();
    let faults = String::from_utf8_lossy(&ran.stderr).to_string();
    assert_eq!(ran.status.code(), Some(0), "{shown}{faults}");
    let values: Vec<&str> = shown.split("MIND> ").map(str::trim).skip(2).collect();
    let want = ["-9223372036854775808", "41", "", "", "10", ""];
    assert_eq!(values, want, "{shown}{faults}");
    assert_eq!(faults.matches("division by zero").count(), 2, "{faults}");
}

/// An element of an integer tensor divides as a value of its type, on both sides of the operator.
#[test]
fn an_element_of_a_tensor() {
    let main = "\
fn quotient(k: i64) -> i64 {
    let least: i64 = -9223372036854775807 - 1 + k;
    let t: tensor<i64[2]> = -1;
    let u: tensor<i32[2]> = -2147483648;
    let q: i32 = u[1] / (k - 1) as i32;
    let r: i32 = u[1] % (k - 1) as i32;
    if least / t[0] != least { return 1; }
    if least % t[1] != 0 { return 2; }
    if q != -2147483648 { return 3; }
    if r != 0 { return 4; }
    return 42;
}
fn score() -> i64 { return quotient(0); }";
    assert_both("division_tensor_element", main, &[], 42);
}
