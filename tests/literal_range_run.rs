// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A literal has the type of its place or of the value beside it. One that this type does not hold
//! keeps the low bits, as in 0.10.8, with a warning that names the cast to write: release 0.11
//! refuses it (E2408). One that fits keeps the width of its neighbour. The values come from exact
//! numbers, wrapped at the width.
//!
//! Mutants: with `OUTSIDE_IS_REFUSED` each program here is refused; without `literal_beside` or
//! `literal_place` the warnings are missing; without `counts` or `widthless` in `literal_beside`
//! right rows have one.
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

/// An equality of an unsigned value with a number below zero has one answer: it is `E2001`.
fn one_answer(op: &str, number: i64, low: i64) -> bool {
    matches!(op, "==" | "!=") && number < 0 && low == 0
}

/// The number that a calculation reads: one below zero beside an unsigned value has its low bits.
fn taken(op: &str, number: i64, range: (i64, i64)) -> i64 {
    match CALCULATED.contains(&op) && number < 0 && range.0 == 0 {
        true => wrapped(number, range),
        false => number,
    }
}

#[test]
fn a_literal_outside_of_the_type_beside_it_has_a_warning_and_its_low_bits() {
    for (ty, held, low, high) in TYPES {
        // One file for each type: each statement has its own line and its own report.
        let mut lines = vec![(format!("let v: {ty} = {held};"), None)];
        let (mut runs, mut offers) = (String::new(), String::new());
        let mut whole = vec![0];
        for (at, op) in operators().enumerate() {
            for (side, number) in [high + 1, low - 1, 1_000_000].into_iter().enumerate() {
                let literal = format!("({number})");
                for right in [true, false] {
                    let (left, behind) = match right {
                        true => ("v", literal.as_str()),
                        false => (literal.as_str(), "v"),
                    };
                    let name = format!("r{at}_{side}_{}", usize::from(right));
                    let kept = !one_answer(op, number, *low);
                    let text = value(op, left, behind);
                    let (a, b) = if right {
                        (*held, number)
                    } else {
                        (number, *held)
                    };
                    whole.push(exact(op, a, b, (-(1 << 40), (1 << 40) - 1)));
                    if kept {
                        let read = taken(op, number, (*low, *high));
                        let (a, b) = if right { (*held, read) } else { (read, *held) };
                        let want = exact(op, a, b, (*low, *high));
                        runs += &format!("    if ({text}) != ({want}) {{ bad = bad + 1; }}\n");
                    }
                    lines.push((format!("let {name}: i64 = {text};"), Some(kept)));
                }
            }
        }
        let body: Vec<&str> = lines.iter().map(|(line, _)| line.as_str()).collect();
        let stem = format!("outside_{ty}");
        let (rc, out) = legs::check(T, &stem, &main_of(&body.join("\n    ")));
        // An unsigned value is never equal to a number below zero: only that is refused.
        assert_eq!(rc != 0, *low == 0, "{ty}: {out}");
        for (at, (line, kept)) in lines.iter().enumerate() {
            let Some(kept) = kept else { continue };
            let here = format!("{stem}.mind:{}:", at + 2);
            let of_line = |word: &str| out.lines().any(|l| l.contains(&here) && l.contains(word));
            // The offered text never cuts the literal: it has the exact value.
            let offer = out
                .lines()
                .find(|l| l.contains(&here) && l.contains(": write `"));
            let form = offer.and_then(|l| l.split(": write `").nth(1)?.split('`').next());
            let form = form.unwrap_or_else(|| panic!("{ty}: {line}: {out}"));
            let form = match line.contains(" if ") {
                true => format!("(if {form} {{ 1 }} else {{ 0 }})"),
                false => form.to_string(),
            };
            offers += &format!("    if {form} != ({}) {{ bad = bad + 1; }}\n", whole[at]);
            assert_eq!(of_line(": error: "), !kept, "{ty}: {line}");
            let waits = "release 0.11 refuses it (E2408)";
            assert!(!kept || of_line(waits), "{ty}: {line}");
        }
        let source = format!(
            "fn score() -> i64 {{\n    let v: {ty} = {held};\n    let mut bad: i64 = 0;\n{runs}{offers}    \
             return bad + 1;\n}}\n"
        );
        assert_both(&format!("kept_{ty}"), &source, &[], 1);
    }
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
const WAITS: &[(&str, &str)] = &[
    ("", "let u: u8 = 44; print((u >> 1) * 1000);"),
    ("", "let u: u8 = 44; let mut j = u >> 1; j = 300; print(j);"),
    ("", "let u: u8 = 1; print(((u & 15) + u) * 1000);"),
    (
        "",
        "let n: i64 = 300; let w: i64 = 1000 + n as u8; print(w);",
    ),
    ("", "let u: u8 = 1; print(u + (500 + 500));"),
    ("", "let mut u: u8 = 1; u += 300; print(u);"),
    ("", "let a: u8 = 1; let mut u = a; u = 300; print(u);"),
    (
        "",
        "let u: u8 = 1; let v: array<i64> = [u + 1000]; print(v[0]);",
    ),
    ("", "let u: u8 = 1; print(u * 0x1FF);"),
    ("", "let x: u8 = if true { 300 } else { 1 }; print(x);"),
    ("", "let x: u8 = -300; print(x);"),
    ("", "let y: u8 = Err(300).unwrap_err(); print(y);"),
    ("", "let x: i32 = -2147483649; print(x);"),
    ("", "let x: i32 = 3000000000; print(x);"),
    ("", "let x: i32 = 0x1FFFFFFFF; print(x);"),
    ("", "let f: f32 = 1.0e40; print(f as i64);"),
    ("", "let f: f32 = 1.5; print((f * -1.0e40) as i64);"),
    ("fn f() -> u8 { return 300; }", "print(f());"),
    ("fn f() -> u8 { 300 }", "print(f());"),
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
    // All bits of the type, with a warning: release 0.11 refuses it.
    ("", "let x: u64 = -1; return (x >> 1) as i64;", i64::MAX),
    (
        "fn f(n: u8) -> i64 { return n as i64; }",
        "return f(-1);",
        255,
    ),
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
    // `& | ^` of 8 or 16 bits give a value of no width, and a name of it is an `i64`.
    ("", "let u: u8 = 44; return (u | 1) * 1000;", 45000),
    (
        "",
        "let u: u8 = 44; let mut j = u & 15; j = 300; return j;",
        300,
    ),
    (
        "",
        "let u: u8 = 44; let j = (u & 15) as i64; return ((u | 1) as i64) * 1000 + j * 1000 + 300;",
        57300,
    ),
    // The result is right, and the warning stands too.
    (
        "",
        "let p: i32 = 1; if p == 3000000000 { return 1; } return 2;",
        2,
    ),
    (
        "",
        "let n: i64 = 300; if n as u8 < 300 { return 1; } return 2;",
        1,
    ),
    ("", "let b: u8 = 44; return (b & 0x1FF) as i64;", 44),
    ("", "let x: i8 = -5; return x & 255;", 251),
    ("", "let x: i8 = -5; return x & 0xFF;", 251),
    (
        "",
        "let x: i16 = -5; let y: i64 = x & 65535; return y;",
        65531,
    ),
    (
        "const K = 300;",
        "let u: u8 = 5; if u < K { return 1; } return 2;",
        1,
    ),
    (
        "",
        "let f: f32 = 3.0; if f < 1.0e39 { return 1; } return 2;",
        1,
    ),
    (
        "",
        "let f: f32 = 3.0; if (f as f64) < 1.0e39 { return 1; } return 2;",
        1,
    ),
    ("", "let u: u8 = 44; return (u + -1) as i64;", 43),
    (
        "",
        "let u: u8 = 44; return match u { 300 => 1, _ => 2 };",
        2,
    ),
    (
        "",
        "let u: u8 = 1; let c = false; return (u + if c { 1000 } else { 1 }) as i64;",
        2,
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
fn each_place_names_a_literal_that_it_does_not_hold() {
    for (at, (items, body)) in WAITS.iter().enumerate() {
        let source = format!("{items}\n{}", main_of(body));
        let (rc, out) = legs::check(T, &format!("waits_{at}"), &source);
        let waits = out.contains("release 0.11 refuses it (E2408)");
        assert!(rc == 0 && waits, "{items} {body}: {out}");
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
