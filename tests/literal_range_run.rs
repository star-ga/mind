// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A literal is never cut. It has the type of its place or of the value beside it, and one that
//! this type does not hold is E2408, which names the cast to write. One that fits keeps the
//! width of its neighbour. The values come from exact numbers, wrapped at the width.
//!
//! Mutants: without `literal_beside` the operand rows pass; without `literal_patterns` the
//! pattern rows pass; without `counts` or `widthless` in `literal_beside` right rows are refused.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!        --test literal_range_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;
use common::project_parity::assert_both;

const T: &str = "literal_range_run";

/// A type, the value of its variable, and its least and its largest number.
const TYPES: &[(&str, i64, i64, i64)] = &[
    ("u8", 44, 0, 255),
    ("i8", 44, -128, 127),
    ("u16", 44, 0, 65535),
    ("i16", -44, -32768, 32767),
];

const CALCULATED: [&str; 5] = ["+", "-", "*", "/", "%"];
const BITS: [&str; 3] = ["&", "|", "^"];
const COMPARED: [&str; 6] = ["==", "!=", "<", "<=", ">", ">="];

fn main_of(body: &str) -> String {
    format!("fn main() -> i64 {{\n    {body}\n    return 0;\n}}\n")
}

/// `number` at the width of the type from `low` to `high`.
fn wrapped(number: i64, (low, high): (i64, i64)) -> i64 {
    (number - low).rem_euclid(high - low + 1) + low
}

fn exact(op: &str, a: i64, b: i64, range: (i64, i64)) -> i64 {
    match op {
        "+" => wrapped(a + b, range),
        "-" => wrapped(a - b, range),
        "*" => wrapped(a * b, range),
        "/" => wrapped(a / b, range),
        "%" => wrapped(a % b, range),
        "&" => a & b,
        "|" => a | b,
        "^" => a ^ b,
        "==" => (a == b).into(),
        "!=" => (a != b).into(),
        "<" => (a < b).into(),
        "<=" => (a <= b).into(),
        ">" => (a > b).into(),
        _ => (a >= b).into(),
    }
}

/// `left op right` as an `i64`.
fn value(op: &str, left: &str, right: &str) -> String {
    if COMPARED.contains(&op) {
        format!("if {left} {op} {right} {{ 1 }} else {{ 0 }}")
    } else {
        format!("({left} {op} {right}) as i64")
    }
}

fn operators() -> impl Iterator<Item = &'static str> {
    CALCULATED.into_iter().chain(BITS).chain(COMPARED)
}

#[test]
fn a_literal_outside_of_the_type_beside_it_is_refused() {
    let mut wrong = Vec::new();
    for (ty, held, low, high) in TYPES {
        // One file for each type: each statement has to have its own refusal.
        let mut lines = vec![format!("let v: {ty} = {held};")];
        for (at, op) in operators().enumerate() {
            for (side, number) in [high + 1, low - 1, 1_000_000].into_iter().enumerate() {
                let number = format!("({number})");
                for (left, right) in [("v", number.as_str()), (number.as_str(), "v")] {
                    let name = format!("r{at}_{side}_{}", usize::from(left == "v"));
                    lines.push(format!("let {name}: i64 = {};", value(op, left, right)));
                }
            }
        }
        let (rc, out) = legs::check(T, &format!("outside_{ty}"), &main_of(&lines.join("\n    ")));
        for (at, line) in lines.iter().enumerate().skip(1) {
            if !out.contains(&format!("outside_{ty}.mind:{}:", at + 2)) {
                wrong.push(line.clone());
            }
        }
        assert!(rc != 0 && out.contains("E2408"), "{ty}: {out}");
    }
    assert!(wrong.is_empty(), "accepted: {wrong:#?}");
}

#[test]
fn a_literal_that_fits_has_the_width_of_its_neighbour() {
    for (ty, held, low, high) in TYPES {
        let mut body = format!("let v: {ty} = {held};\n    let mut bad: i64 = 0;\n");
        for op in operators() {
            for number in [*high, *low, 7] {
                let literal = format!("({number})");
                for (left, right, a, b) in [
                    ("v", literal.as_str(), *held, number),
                    (literal.as_str(), "v", number, *held),
                ] {
                    if b == 0 && matches!(op, "/" | "%") {
                        continue;
                    }
                    let want = exact(op, a, b, (*low, *high));
                    let got = value(op, left, right);
                    body += &format!("    if ({got}) != ({want}) {{ bad = bad + 1; }}\n");
                }
            }
        }
        let source = format!("fn score() -> i64 {{\n    {body}    return bad + 1;\n}}\n");
        assert_both(&format!("inside_{ty}"), &source, &[], 1);
    }
}

/// Items and the body of `main`; each program has a literal that its type does not hold.
const REFUSED: &[(&str, &str)] = &[
    // `& | ^` have the type of their operands.
    ("", "let u: u8 = 44; print((u | 1) * 1000);"),
    ("", "let u: u8 = 44; let mut j = u & 15; j = 300; print(j);"),
    ("", "let u: u8 = 1; print(((u & 15) + u) * 1000);"),
    (
        "",
        "let n: i64 = 300; let w: i64 = 1000 + n as u8; print(w);",
    ),
    ("", "let u: u8 = 1; print(u + (500 + 500));"),
    (
        "",
        "let u: u8 = 1; let c = true; print(u + if c { 1000 } else { 1 });",
    ),
    ("", "let mut u: u8 = 1; u += 300; print(u);"),
    ("", "let a: u8 = 1; let mut u = a; u = 300; print(u);"),
    (
        "",
        "let u: u8 = 1; let v: array<i64> = [u + 1000]; print(v[0]);",
    ),
    ("", "let u: u8 = 1; print(u * 0x1FF);"),
    ("", "let x: u8 = if true { 300 } else { 1 }; print(x);"),
    ("", "let x: u64 = -1; print(x);"),
    ("", "let x: i32 = 3000000000; print(x);"),
    ("", "let x: i32 = 0x1FFFFFFFF; print(x);"),
    ("", "let p: i32 = 1; if p == 3000000000 { print(p); }"),
    ("", "let u: u8 = 1; print(match u { 300 => 1, _ => 0 });"),
    ("", "let u: i8 = 1; print(match u { -129 => 1, _ => 0 });"),
    (
        "",
        "let t: (u8, i64) = (1, 1); print(match t { (256, _) => 1, _ => 0 });",
    ),
    ("", "let f: f32 = 1.0e40; print(f as i64);"),
    ("", "let f: f32 = 1.5; print((f * -1.0e40) as i64);"),
    ("fn f() -> u8 { return 300; }", "print(f());"),
    ("fn f() -> u8 { 300 }", "print(f());"),
    ("fn f(n: u8) -> i64 { return n as i64; }", "print(f(-1));"),
    ("const N: u8 = 300;", "print(N);"),
    ("struct S { n: u8 }", "let s = S { n: 300 }; print(s.n);"),
    (
        "struct S { n: u8 }",
        "let mut s = S { n: 3 }; s.n = 300; print(s.n);",
    ),
    (
        "fn id<T>(x: T) -> T { return x; }",
        "let u: u8 = 1; print(id(u + 1000));",
    ),
];

/// Items, the body of `score`, and its value: the twins, which keep their values.
const RIGHT: &[(&str, &str, i64)] = &[
    (
        "",
        "let n: i64 = 300; return 1000 + (n as u8) as i64;",
        1044,
    ),
    ("", "let x: u8 = 300 as u8; return x as i64;", 44),
    (
        "",
        "let x: u64 = -1 as u64; if x > 5 { return 1; } return 2;",
        1,
    ),
    ("", "let x: i8 = 0xFF; return x as i64;", -1),
    ("", "let x: i8 = 5; return (x - 6) & 0xFF;", 255),
    ("", "let x: i8 = -128; return x as i64;", -128),
    ("", "let p: i32 = 5; return p + 3000000000;", 3000000005),
    ("const K = 1000;", "let u: u8 = 44; return u + K;", 1044),
    // A constant without a written type is an `i64`.
    (
        "const K = 5;",
        "let u: u8 = 44; return (u + K) * 1000;",
        49000,
    ),
    (
        "",
        "let u: u8 = 44; let j = (u & 15) as i64; return ((u | 1) as i64) * 1000 + j * 1000 + 300;",
        57300,
    ),
    // Beside 64 bits an order answers for the numbers.
    ("", "let p: u64 = 1; if p > -1 { return 1; } return 2;", 1),
    // The counter of a loop has 64 bits, whatever type its bounds have.
    (
        "",
        "let u: u8 = 3; let mut s = 0; for i in 1..u { s = s + i * 1000; } return s;",
        3000,
    ),
    (
        "",
        "let u: u8 = 1; return match u { 1 => 300, _ => 1000 };",
        300,
    ),
    (
        "",
        "let f: f32 = 3.4028235e38; if f > 1.0 { return 1; } return 2;",
        1,
    ),
    (
        "",
        "let f: f32 = 0.1; if f * 10.0 == 1.0 { return 1; } return 2;",
        1,
    ),
];

#[test]
fn each_place_refuses_a_literal_that_it_does_not_hold() {
    for (at, (items, body)) in REFUSED.iter().enumerate() {
        let source = format!("{items}\n{}", main_of(body));
        let (rc, out) = legs::check(T, &format!("refused_{at}"), &source);
        assert!(rc != 0 && out.contains("E2408"), "{items} {body}: {out}");
    }
}

#[test]
fn the_neighbours_keep_their_values() {
    for (at, (items, body, want)) in RIGHT.iter().enumerate() {
        let source = format!("{items}\nfn score() -> i64 {{ {body} }}\n");
        // The exit status keeps 8 bits: `score` is compared in the program.
        let whole = format!(
            "{}\nfn score() -> i64 {{ if inner() == ({want}) {{ return 1; }} return 2; }}\n",
            source.replace("fn score()", "fn inner()")
        );
        assert_both(&format!("right_{at}"), &whole, &[], 1);
    }
}
