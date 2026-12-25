// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two variables that start with one value, and a loop that changes one of them.
//!
//! `let mut y = c; let mut x = c;` are two variables: a change of `y` in a loop is no change of
//! `x` or `c`. Each row runs in a compiled library and under `mindc test`. Every right value is
//! worked out from the source.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test loop_equal_start_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "common/scope_rows.rs"]
mod scope_rows;

use std::process::Command;

const DECLS: &str = "\
enum E { V(i64), N }
struct P { a: i64, b: i64 }
const K: i64 = 3;
fn two(v: i64) -> i64 { return v * 2; }
fn up(p: P) -> i64 { p.a = p.a + 1; return p.a; }
fn tried(o: Option<i64>) -> Option<i64> { let mut x: Option<i64> = o; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; n = n + o?; x = Some(9); } return Some(n); }
fn put(p: P) -> E { return E::V(up(p)); }
fn some(p: P) -> Option<i64> { return Some(up(p)); }
fn asked(p: P) -> Option<i64> { let q: i64 = match some(p)? { 9 => 1, 8 => 2, _ => 3 }; return Some(p.a * 10 + q); }
";
/// The start of most rows. The argument is 3, so the loop runs three times.
const HEAD: &str = "let mut y: i64 = c; let mut x: i64 = c; let mut n: i64 = 0; \
                    let mut w: i64 = 0; while w < 3 { w = w + 1;";

/// Each row "argument, right value, body" on both engines. `@` stands for [`HEAD`].
fn both(table: &str) {
    let table = table.replace('@', HEAD);
    scope_rows::values(DECLS, &table);
    let mut source = DECLS.to_string();
    let mut count = 0;
    for row in table
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("//"))
    {
        let [argument, right, body] = row.splitn(3, ' ').collect::<Vec<_>>()[..] else {
            panic!("a row has three parts: {row}");
        };
        source += &format!(
            "fn row_{count}(c: i64) -> i64 {{ {body} }}\n#[test]\nfn case_{count}() {{\n    \
             let got: i64 = row_{count}({argument});\n    \
             assert got == {right}, \"row {count}\";\n}}\n"
        );
        count += 1;
    }
    let dir = tempfile::tempdir().expect("scratch folder");
    std::fs::write(dir.path().join("rows.mind"), source).expect("write the rows");
    let out = Command::new(common::require_mindc())
        .args(["test", "rows.mind"])
        .current_dir(dir.path())
        .output()
        .expect("spawn mindc test");
    let log = String::from_utf8_lossy(&out.stdout);
    let passed = log.contains(&format!("{count} passed; 0 failed"));
    assert!(out.status.success() && passed, "{log}");
}

/// A region changes `x` only when it is taken; no expression reads `x`.
#[test]
fn a_region_hands_on_the_other_variable() {
    both(
        "
3 301 @ y = 1; if w > 50 { x = 7; } } return x * 100 + y;
3 301 @ if w > 50 { x = 7; } y = 1; } return x * 100 + y;
3 701 @ y = 1; if w == 2 { x = 7; } } return x * 100 + y;
3 103 @ x = 1; if w > 50 { y = 7; } } return x * 100 + y;
3 301 @ y = 1; if w < 50 { n = 1; } else { x = 7; } } return x * 100 + y;
3 301 @ y = 1; if w > 50 { x = 7; } else if w > 40 { x = 8; } } return x * 100 + y;
3 301 @ if w < 50 { y = 1; } if w > 50 { x = 7; } } return x * 100 + y;
3 301 @ y = 1; if w < 50 { if w > 40 { x = 7; } } } return x * 100 + y;
3 301 @ y = 1; match w { 90 => { x = 7; } _ => { } } } return x * 100 + y;
3 301 @ y = 1; match E::V(w) { E::V(q) => { if q > 50 { x = q; } } _ => { x = 8; } } } return x * 100 + y;
3 301 @ y = 1; { if w > 50 { x = 7; } } } return x * 100 + y;
3 301 @ y = 1; region { if w > 50 { x = 7; } } } return x * 100 + y;
3 301 @ y = 1; let q: i64 = { if w > 50 { x = 7; } 2 }; n = n + q; } return x * 100 + y;
3 301 @ y = 1; let q: i64 = if w > 50 { x = 7; 1 } else { 2 }; n = n + q; } return x * 100 + y;
3 301 @ y = 1; if { if w > 50 { x = 7; } w } > 90 { w = 0; } } return x * 100 + y;
3 301 @ y = 1; if w > 0 && { if w > 50 { x = 7; } w } > 90 { w = 0; } } return x * 100 + y;
3 301 let mut y: i64 = c; let mut x: i64 = c; let mut w: i64 = 0; while { if w > 50 { x = 7; } w } < 3 { w = w + 1; y = 1; } return x * 100 + y;
",
    );
}

#[test]
fn an_inner_loop_hands_on_the_other_variable() {
    both(
        "
3 301 @ y = 1; let mut v: i64 = 0; while v < 0 { v = v + 1; x = 7; } } return x * 100 + y;
3 301 @ y = 1; for v in 0..0 { x = 7; } } return x * 100 + y;
3 301 @ y = 1; let mut v: i64 = 0; while v < 2 { v = v + 1; if w > 50 { x = 7; } } } return x * 100 + y;
3 301 @ let mut v: i64 = 0; while v < 2 { v = v + 1; y = 1; if w > 50 { x = 7; } } } return x * 100 + y;
3 301 @ let mut v: i64 = 0; while v < 2 { v = v + 1; if w > 50 { x = 7; } } y = 1; } return x * 100 + y;
3 301 @ y = 1; let mut v: i64 = 0; loop { v = v + 1; if v > 2 { break; } if w > 50 { x = 7; continue; } } } return x * 100 + y;
3 301 @ y = 1; for v in 0..2 { for u in 0..2 { if u > 50 { x = 7; } } } } return x * 100 + y;
3 309 @ let mut z: i64 = x; for v in 0..2 { z = 9; if v > 50 { x = 7; } } y = z; } return x * 100 + y;
",
    );
}

/// The exit hands on each variable of its loop.
#[test]
fn an_exit_hands_on_the_other_variable() {
    both(
        "
3 301 @ y = 1; if w == 1 { break; } x = 7; } return x * 100 + y;
3 301 @ y = 1; if w < 50 { continue; } x = 7; } return x * 100 + y;
3 701 @ y = 1; if w == 2 { break; } x = 7; } return x * 100 + y;
3 301 @ if w == 1 { y = 1; break; } x = 7; } return x * 100 + y;
3 301 let mut y: i64 = c; let mut x: i64 = c; let mut w: i64 = 0; loop { w = w + 1; y = 1; if w > 2 { break; } if w < 50 { continue; } x = 7; } return x * 100 + y;
3 301 let mut y: i64 = c; let mut x: i64 = c; for w in 0..9 { y = 1; if w < 50 { continue; } x = 7; } return x * 100 + y;
3 301 @ y = 1; match w { 1 => { break; } _ => { } } x = 7; } return x * 100 + y;
",
    );
}

/// The other loops, more names, and each start that gives two names one value.
#[test]
fn each_loop_and_each_start() {
    both(
        "
3 301 let mut y: i64 = c; let mut x: i64 = c; for w in 0..3 { y = 1; if w > 50 { x = 7; } } return x * 100 + y;
3 301 let xs: array<i64> = [2, c, 4]; let mut y: i64 = c; let mut x: i64 = c; for e in xs { y = 1; if e > 50 { x = 7; } } return x * 100 + y;
3 304 @ y = 1; #[collapse] for i in 0..3 { y = y + i; } if w > 50 { x = 7; } } return x * 100 + y;
3 3021 @ let mut z: i64 = c; y = 1; } let mut z: i64 = x; w = 0; while w < 3 { w = w + 1; y = 2; if w > 50 { z = 7; } if w > 50 { x = 7; } if w == 3 { n = 1; } } return z * 1000 + y * 10 + n;
3 4 let s: array<i64> = [4, 1]; let o: array<i64> = [7, 1]; let mut y: array<i64> = s; let mut x: array<i64> = s; let mut w: i64 = 0; while w < 3 { w = w + 1; y = o; if w > 50 { x = o; } } return x[0];
3 331 let mut z: i64 = c; let mut y: i64 = c; let mut x: i64 = c; let mut w: i64 = 0; while w < 3 { w = w + 1; x = 1; if w > 50 { y = 7; } if w > 60 { z = 8; } } return z * 100 + y * 10 + x;
3 301 let k: i64 = c * 1; let mut y: i64 = k; let mut x: i64 = y; let mut w: i64 = 0; while w < 3 { w = w + 1; y = 1; if w > 50 { x = 7; } } return x * 100 + y;
3 601 let k: i64 = two(c); let mut y: i64 = k; let mut x: i64 = k; let mut w: i64 = 0; while w < 3 { w = w + 1; y = 1; if w > 50 { x = 7; } } return x * 100 + y;
3 301 let mut y: i64 = K; let mut x: i64 = K; let mut w: i64 = 0; while w < c { w = w + 1; y = 1; if w > 50 { x = 7; } } return x * 100 + y;
3 301 let mut y: i64 = 0; let mut x: i64 = 0; x = c; y = x; let mut w: i64 = 0; while w < 3 { w = w + 1; y = 1; if w > 50 { x = 7; } } return x * 100 + y;
3 301 let p: P = P { a: c, b: 1 }; let k: i64 = p.a; let mut y: i64 = k; let mut x: i64 = k; let mut w: i64 = 0; while w < 3 { w = w + 1; y = 1; if w > 50 { x = 7; } } return x * 100 + y;
",
    );
}

/// An expression of the loop reads the variable that does not change.
#[test]
fn an_expression_reads_the_other_name() {
    both(
        "
// The guard of an arm.
3 0 @ x = x + 1; match w { q if c > 3 => { n = n + 1; } _ => { } } } return n;
3 3 @ x = x + 1; match w { q if q > 50 => { n = 9; } r if c == 3 => { n = n + 1; } _ => { } } } return n;
3 0 @ x = x + 1; let q: i64 = match w { r if c > 3 => 1, _ => 0 }; n = n + q; } return n;
// `~` and the end of a range.
3 -12 @ x = x + 1; n = n + ~c; } return n;
3 2 let mut n: i64 = 0; let mut e: i64 = c - 6; for i in 0..~e { e = e + 1; n = n + 1; } return n;
3 108 let p: P = P { a: c - 6, b: 1 }; let mut n: i64 = 0; for i in 0..~up(p) { n = n + 1; } return n * 100 + p.a + 10;
// The forms that were seen before.
3 9 @ x = x + 1; n = n + c; } return n;
3 18 @ x = x + 1; n = n + two(c); } return n;
3 21 let xs: array<i64> = [5, 6, 7, 7]; let mut x: i64 = c; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x = 0; n = n + xs[c]; } return n;
",
    );
}

/// The value of a `match` is evaluated one time, whatever holds the call. `up` counts in `p.a`.
#[test]
fn a_match_evaluates_its_value_one_time() {
    both(
        "
3 43 let p: P = P { a: c, b: 1 }; let q: i64 = match { up(p) } { 9 => 1, 8 => 2, _ => 3 }; return p.a * 10 + q;
3 43 let p: P = P { a: c, b: 1 }; let q: i64 = match ~up(p) { 9 => 1, 8 => 2, _ => 3 }; return p.a * 10 + q;
3 43 let p: P = P { a: c, b: 1 }; let q: i64 = match if c > 0 { up(p) } else { 0 } { 9 => 1, 8 => 2, _ => 3 }; return p.a * 10 + q;
3 43 let p: P = P { a: c, b: 1 }; let q: i64 = match (match c { 3 => up(p), _ => 0 }) { 9 => 1, 8 => 2, _ => 3 }; return p.a * 10 + q;
3 44 let p: P = P { a: c, b: 1 }; let q: i64 = match { put(p) } { E::V(v) => v, E::N => 9 }; return p.a * 10 + q;
// It was right before.
3 43 let p: P = P { a: c, b: 1 }; let q: i64 = match up(p) { 9 => 1, 8 => 2, _ => 3 }; return p.a * 10 + q;
",
    );
}

/// `?` and a closure: the interpreter does not take them.
#[test]
fn only_in_the_build() {
    scope_rows::values(
        DECLS,
        "
3 9 return match tried(Some(c)) { Some(v) => v, None => 100 };
3 43 return match asked(P { a: c, b: 1 }) { Some(v) => v, None => 100 };
3 12 let f = |c; a: i64| -> i64 { a + c }; let mut x: i64 = c; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x = x + 1; n = n + f(1); } return n;
",
    );
}

/// The store of an element changes one array of the two.
#[test]
fn a_fixed_array() {
    both(
        "
3 9 let a: [i64; 2] = [3, 5]; let mut x: [i64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x[0] = 4; n = n + a[0]; } return n;
3 6 let a: [i64; 2] = [3, 5]; let mut x: [i64; 2] = a; let mut n: i64 = 0; for i in 0..2 { x[i] = 9; n = n + a[0]; } return n;
3 45 let a: [i64; 2] = [3, 5]; let mut x: [i64; 2] = a; let mut y: [i64; 2] = a; let mut w: i64 = 0; while w < 3 { w = w + 1; x[0] = 4; y[1] = 5; } return x[0] * 10 + y[1];
3 334 let a: [i64; 2] = [3, 3]; let mut x: [i64; 2] = a; let mut y: [i64; 2] = a; let mut w: i64 = 0; while w < 3 { w = w + 1; x[0] = 4; y[1] = 7; } return y[0] * 100 + x[1] * 10 + x[0];
3 31 let a: [i64; 2] = [3, 3]; let mut x: [i64; 2] = a; let mut y: [i64; 2] = a; let mut w: i64 = 0; while w < 3 { w = w + 1; y[0] = 1; if w > 50 { x[0] = 7; } } return x[0] * 10 + y[0];
3 9 let a: [i64; 2] = [3, 5]; let mut x: [i64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; if w > 0 { x[0] = 4; } n = n + a[0]; } return n;
3 18 let a: [i64; 2] = [3, 5]; let mut x: [i64; 2] = a; let mut n: i64 = 0; for i in 0..3 { for j in 0..2 { x[j] = 4; n = n + a[0]; } } return n;
3 9 let a: [i64; 2] = [c, 5]; let mut x: [i64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; match w { q if a[0] == 3 => { n = n + 3; } _ => { } } x[0] = 4; } return n;
3 3 let a: [f64; 2] = [1.5, 1.0]; let mut x: [f64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x[0] = 9.5; if a[0] < 2.0 { n = n + 1; } } return n;
3 9 let a: [u8; 2] = [3, 5]; let mut x: [u8; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x[0] = 9; n = n + a[0] as i64; } return n;
3 9 let a: [i32; 2] = [3, 5]; let mut x: [i32; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x[0] = 9; n = n + a[0] as i64; } return n;
3 3 let a: [bool; 2] = [true, true]; let mut x: [bool; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x[0] = false; n = n + if a[0] { 1 } else { 0 }; } return n;
// The store reads its own array, and the condition the other one.
3 6 let a: [i64; 2] = [c, 2]; let mut x: [i64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 2 { let t: i64 = a[0]; x[0] = x[0] + 1; n = n + t; w = w + 1; } return n;
3 7 let a: [i64; 2] = [c, 2]; let mut x: [i64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 2 { let t: i64 = x[0]; x[0] = x[0] + 1; n = n + t; w = w + 1; } return n;
3 37 let a: [i64; 2] = [c, 2]; let mut x: [i64; 2] = a; let mut w: i64 = 0; while w < a[0] + 1 && w < 50 { x[0] = x[0] + 1; w = w + 1; } return a[0] * 10 + x[0];
3 1773 let a: [i64; 2] = [1, 2]; let mut x: [i64; 2] = a; let mut y: [i64; 2] = a; let mut w: i64 = 0; while w < 2 { x[w] = 7; y[0] = y[0] + 1; w = w + 1; } return a[0] * 1000 + x[0] * 100 + x[1] * 10 + y[0];
3 12 let a: [i64; 2] = [4, 1]; let mut x: [i64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; n = n + a[0]; x = [7, 1]; } return n;
",
    );
}

/// One variable is assigned whole, and the other one is read in the loop: an array or a float
/// has an MLIR type that the integer addition of the start copy does not take.
#[test]
fn an_array_or_a_float_assigned_whole() {
    both(
        "
3 3 let a: [i64; 2] = [c, 5]; let b: [i64; 2] = [9, 9]; let mut x: [i64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x = b; match w { q if a[0] > 0 => { n = n + 1; } _ => { } } } return n;
3 18 let a: [i64; 2] = [c, 5]; let b: [i64; 2] = [9, 9]; let mut x: [i64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; n = n + a[0]; x = b; } return n + x[1];
3 18 let a: [f64; 2] = [1.5, 2.5]; let b: [f64; 2] = [9.0, 9.0]; let mut x: [f64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; n = n + (a[0] * 2.0) as i64; x = b; } return n + x[1] as i64;
3 35 let a: [i64; 2] = [c, 5]; let mut x: [i64; 2] = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; n = a[0]; x = x; } x[0] = 5; return a[0] * 10 + x[0];
3 3 let a: f64 = 5.0; let b: f64 = 0.0; let mut x: f64 = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x = b; match w { q if a > 1.0 => { n = n + 1; } _ => { } } } return n;
3 3 let a: f32 = 5.0; let b: f32 = 0.0; let mut x: f32 = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x = b; if a > 1.0 as f32 { n = n + 1; } } return n;
",
    );
}

/// `x` has the start value after the loop, for each type of a variable.
#[test]
fn each_type() {
    let row = |ty: &str, start: &str, other: &str, read: &str, right: i64| {
        format!(
            "3 {right} let s: {ty} = {start}; let mut y: {ty} = s; let mut x: {ty} = s; \
             let mut w: i64 = 0; while w < 3 {{ w = w + 1; y = {other}; \
             if w > 50 {{ x = {other}; }} }} return {read};\n"
        )
    };
    let table = [
        row("f64", "1.5", "9.5", "if x < 2.0 { 1 } else { 0 }", 1),
        row("i32", "5 as i32", "9 as i32", "x as i64", 5),
        row("u32", "5 as u32", "9 as u32", "x as i64", 5),
        row("u8", "c as u8", "9 as u8", "x as i64", 3),
        row("i8", "c as i8", "9 as i8", "x as i64", 3),
        row("u16", "c as u16", "9 as u16", "x as i64", 3),
        row("u64", "c as u64", "9 as u64", "x as i64", 3),
        row("bool", "true", "false", "if x { 1 } else { 0 }", 1),
        row("String", "\"abc\"", "\"zz\"", "x.len()", 3),
        row("P", "P { a: 4, b: 1 }", "P { a: 7, b: 1 }", "x.a", 4),
        row(
            "E",
            "E::V(4)",
            "E::N",
            "match x { E::V(q) => q, _ => 100 }",
            4,
        ),
        row(
            "Option<i64>",
            "Some(4)",
            "None",
            "match x { Some(q) => q, None => 100 }",
            4,
        ),
    ];
    both(&table.concat());
}

/// They were right before, and stay so.
#[test]
fn controls() {
    both(
        "
3 101 @ y = 1; x = 1; } return x * 100 + y;
3 101 let mut y: i64 = 3; let mut x: i64 = 1; let mut w: i64 = 0; while w < c { w = w + 1; y = 1; if w > 50 { x = 7; } } return x * 100 + y;
3 3 let start: i64 = c; let mut x: i64 = start; let mut w: i64 = 0; while w < 3 { w = w + 1; x = x + 1; } return start;
3 3 let a: [i64; 2] = [3, 5]; let mut x: [i64; 2] = a; let mut w: i64 = 0; while w < 3 { w = w + 1; x[0] = 4; } return a[0];
3 3 let a: [i64; 2] = [3, 5]; let mut x: [i64; 2] = a; x[0] = 4; return a[0];
3 5 @ y = 9; if w > 0 { x = 5; } } return x;
// Two names of one `array<T>` are one collection: a store by one name is seen by the other.
3 12 let a: array<i64> = [3, 5]; let mut x: array<i64> = a; let mut n: i64 = 0; let mut w: i64 = 0; while w < 3 { w = w + 1; x[0] = 4; n = n + a[0]; } return n;
",
    );
}

/// Both variables of one start are written, and the loop reads neither: a conditional store,
/// three names, an inner loop, `break` and `continue`, by `while` and by `for`.
#[test]
fn both_names_written_and_neither_read() {
    both(
        "
3 1007 let mut x: i64 = c; let mut y: i64 = c; let mut w: i64 = 0; while w < 5 { w = w + 1; if w == 2 { x = 1; y = 7; } } return x * 1000 + y;
3 1007 let mut x: i64 = c; let mut y: i64 = c; for w in 0..5 { if w == 2 { x = 1; y = 7; } } return x * 1000 + y;
3 1007 let mut x: i64 = c; let mut y: i64 = x; let mut w: i64 = 0; while w < 5 { w = w + 1; if w == 2 { x = 1; y = 7; } } return x * 1000 + y;
3 1009 let mut x: i64 = c; let mut y: i64 = c; let mut w: i64 = 0; while w < 5 { w = w + 1; if w == 2 { x = 1; } if w == 3 { y = 9; } } return x * 1000 + y;
3 2009 let mut x: i64 = c; let mut y: i64 = c; for a in 0..3 { for w in 0..5 { if w == 2 { x = a; y = a + 7; } } } return x * 1000 + y;
3 124 let mut x: i64 = c; let mut y: i64 = c; let mut z: i64 = c; for w in 0..5 { if w == 1 { x = 1; } if w == 2 { y = 2; } if w == 3 { z = 4; } } return x * 100 + y * 10 + z;
3 4007 let mut x: i64 = c; let mut y: i64 = c; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 5 { break; } x = w; y = 7; } return x * 1000 + y;
3 8007 let mut x: i64 = c; let mut y: i64 = c; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 9 { continue; } x = w; y = 7; } return x * 1000 + y;
3 2008 let mut x: i64 = c; let mut y: i64 = c; for w in 0..9 { if w == 5 { break; } x = 2; y = w + 4; } return x * 1000 + y;
3 71 let mut x: i64 = c; let mut y: i64 = x; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 5 { break; } y = 1; x = 7; } return x * 10 + y;
3 7001 let mut x: i64 = c; let mut y: i64 = x; for w in 0..5 { if w == 4 { break; } y = 1; x = 7; } return x * 1000 + y;
",
    );
}

/// The same while a `let` in the body hides one of the two names at the exit.
#[test]
fn a_hidden_name_and_one_start() {
    both(
        "
3 7001 let mut x: i64 = c; let mut y: i64 = x; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 3 { let x: i64 = 7; break; } y = 1; x = 7; } return x * 1000 + y;
3 7001 let mut x: i64 = c; let mut y: i64 = x; let mut w: i64 = 0; while w < 3 { w = w + 1; if w == 3 { let x: i64 = 7; continue; } y = 1; x = 7; } return x * 1000 + y;
3 1 let mut x: i64 = c; let mut y: i64 = x; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 3 { let x: i64 = 70; break; } y = 1; x = 7; } return y;
3 7 let mut x: i64 = c; let mut y: i64 = x; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 3 { let y: i64 = 70; break; } y = 1; x = 7; } return x;
10 3005 let mut x: i64 = c; let mut y: i64 = c; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 4 { let y: i64 = 5; break; } x = w; y = 5; } return x * 1000 + y;
3 72 let mut x: i64 = c; let mut y: i64 = x; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 2 { let x: i64 = 100; break; } y = 1 + w; x = 7; } return x * 10 + y;
3 107001 let mut x: i64 = c; let mut y: i64 = x; let mut w: i64 = 0; let mut t: i64 = 0; while w < 3 { w = w + 1; if w == 3 { { let x: i64 = 100; t = t + x; continue; } } y = 1; x = 7; } return t * 1000 + x * 1000 + y;
3 7001 let mut x: i64 = c; let mut y: i64 = x; for w in 0..5 { if w == 4 { let x: i64 = 9; break; } y = 1; x = 7; } return x * 1000 + y;
3 7001 let mut x: i64 = c; let mut y: i64 = c; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 5 { let x: i64 = 100; break; } y = 1; x = 7; } return x * 1000 + y;
0 1002 let mut x: i64 = c; let mut y: i64 = c; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 4 { let y: i64 = 50; break; } if w == 2 { x = 1; } y = w - 1; } return x * 1000 + y;
",
    );
}

/// Right before as well: a body that writes both on every path, two literals, and reads.
#[test]
fn one_start_that_was_right() {
    both(
        "
3 4008 let mut x: i64 = c; let mut y: i64 = c; for i in 0..5 { x = i; y = i * 2; } return x * 1000 + y;
3 6005 let mut x: i64 = c; let mut y: i64 = c; for w in 0..5 { let t: i64 = x; x = y + 1; y = t; } return x * 1000 + y;
3 1007 let mut x: i64 = 3; let mut y: i64 = 3; for w in 0..5 { if w == 2 { x = 1; y = 7; } } return x * 1000 + y;
3 6 let mut x: i64 = c; let mut y: i64 = c; for i in 0..6 { let v: i64 = (i * 5) % 7; if v < x { x = v; } if v > y { y = v; } } return x * 1000 + y;
",
    );
}
