// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `break` or a `continue` hands over the variables that the head of its loop sees.
//!
//! A binding in the body with the name of such a variable is a variable of its own: the outer
//! one has its value after the exit, in the next iteration and behind the loop. Each row runs in
//! a compiled library and under `mindc test`. Every right value is worked out from the source.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test loop_exit_outer_name_run`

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

const DECLS: &str = "enum E { V(i64), S { x: i64 }, N }\n";
/// The start of most rows; the loop runs `c` times and changes `x` only in a branch not taken.
const HEAD: &str =
    "let mut x: i64 = 5; let mut y: i64 = 0; let mut w: i64 = 0; while w < c { w = w + 1;";

/// Each row "argument, right value, body" on both engines. `@` stands for [`HEAD`].
fn both(table: &str) {
    let table = table.replace('@', HEAD);
    scope_rows::values(DECLS, &table);
    let rows = table
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("//"));
    let mut source = DECLS.to_string();
    let mut count = 0;
    for (at, row) in rows.enumerate() {
        let [argument, right, body] = row.splitn(3, ' ').collect::<Vec<_>>()[..] else {
            panic!("a row has three parts: {row}");
        };
        source += &format!(
            "fn row_{at}(c: i64) -> i64 {{ {body} }}\n#[test]\nfn case_{at}() {{\n    \
             let got: i64 = row_{at}({argument});\n    assert got == {right}, \"row {at}\";\n}}\n"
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

/// The `let` stands in a branch.
#[test]
fn a_let_in_a_branch() {
    both(
        "
3 5 @ if w <= 10 { let x: i64 = x + -5; if w != x * 6 { continue; } } else { x = 41; } } return x;
3 5 @ if w <= 10 { let x: i64 = x + -5; if w != x * 6 { continue; } } } return x;
3 41 @ if w <= 2 { let x: i64 = x + -5; if w != x * 6 { continue; } } else { x = 41; } } return x;
3 5 @ if w <= 10 { let x: i64 = x + -5; if w != x * 6 { break; } } else { x = 41; } } return x;
3 5 let mut x: i64 = 5; for w in 1..c { if w <= 10 { let x: i64 = x + -5; if w != x * 6 { continue; } } else { x = 41; } } return x;
3 5 let mut x: i64 = 5; let mut w: i64 = 0; loop { w = w + 1; if w > c { break; } if w <= 10 { let x: i64 = x + -5; if w != x * 6 { continue; } } else { x = 41; } } return x;
3 0 @ if w <= 10 { let x: i64 = x + -5; if w != x * 6 { return x; } } else { x = 41; } } return x;
3 5 @ if w > 1 { return x; } if w <= 10 { let x: i64 = 9; if x == 9 { continue; } } else { x = 41; } } return 0;
3 5 @ if w <= 10 { let x: i64 = x + -5; if w != x * 6 { continue; } } else if w == 50 { x = 41; } else { x = 42; } } return x;
3 5 @ if w > 10 { x = 41; } else { let x: i64 = x + -5; if w != x * 6 { continue; } } } return x;
3 5 @ if w > 50 { x = 41; } else if w <= 10 { let x: i64 = x + -5; if w != x * 6 { continue; } } else { x = 42; } } return x;
3 5 @ match w { 9 => { x = 41; }, _ => { let x: i64 = x + -5; if w != x * 6 { continue; } }, } } return x;
3 5 @ if w <= 10 { if w <= 9 { let x: i64 = x + -5; if w != x * 6 { continue; } } else { x = 7; } } else { x = 41; } } return x;
3 5 @ if w <= 10 { if w <= 9 { let x: i64 = x + -5; if w != x * 6 { continue; } } } else { x = 41; } } return x;
3 5 @ if w <= 10 { let mut x: i64 = 5; x = x + 1; if w != x * 6 { continue; } } else { x = 41; } } return x;
3 500 @ if w <= 10 { let x: i64 = x + -5; if w != x * 6 { continue; } y = y + 1; } else { x = 41; } y = y + 10; } return x * 100 + y;
// The branch assigns the outer variable first, or in the value of the `let`: 5 + 3 * 3.
3 14 @ if w <= 10 { x = x + 3; let x: i64 = 7; if x == 7 { continue; } } else { x = 41; } } return x;
3 14 @ if w <= 10 { let x: i64 = { x = x + 3; 7 }; if x == 7 { continue; } } else { x = 41; } } return x;
// Two bindings, one after the other and one in the other.
3 5 @ if w <= 10 { let x: i64 = 7; let x: i64 = x + 1; if x == 8 { continue; } } else { x = 41; } } return x;
3 5 @ if w <= 10 { let x: i64 = 7; if w > 0 { let x: i64 = 8; if x == 8 { continue; } } } else { x = 41; } } return x;
",
    );
}

/// The `let` stands in the body itself.
#[test]
fn a_let_in_the_body() {
    both(
        "
3 5 @ if w > 10 { x = 41; } let x: i64 = x + -5; if w != x * 6 { continue; } } return x;
3 14 @ x = x + 3; let x: i64 = 7; if x == 7 { continue; } } return x;
3 5 let mut x: i64 = 5; let mut w: i64 = 0; loop { w = w + 1; if w > c { break; } if w > 10 { x = 41; } let x: i64 = 9; if x == 9 { continue; } } return x;
3 5 let mut x: i64 = 5; for w in 0..c { if w > 10 { x = 41; } let x: i64 = 9; if x == 9 { continue; } } return x;
3 5 let xs: array<i64> = [2, c, 4]; let mut x: i64 = 5; for e in xs { if e > 90 { x = 41; } let x: i64 = e; if x > 2 { continue; } } return x;
// `y` starts with the value of `x`.
3 3 let mut x: i64 = c; let mut y: i64 = x; let mut w: i64 = 0; while w < 9 { w = w + 1; y = y + 1; if w > 50 { x = 7; } let x: i64 = 1; if w + x == 5 { break; } } return x;
3 10 let mut y: i64 = c; let mut x: i64 = y; let mut w: i64 = 0; while w < 9 { w = w + 1; y = y + 1; if w > 50 { x = 7; } let x: i64 = 1; if w + x == 5 { break; } } return x + y;
",
    );
}

/// Each other binding of a body.
#[test]
fn a_tuple_let() {
    both(
        "
3 5 @ if w <= 10 { let (x, q) = (x + -5, 1); if w != x * 6 + q + 9 { continue; } } else { x = 41; } } return x;
3 5 @ if w > 10 { x = 41; } let (q, x) = (1, w); if x + q > 0 { continue; } } return x;
3 5 @ if w > 10 { x = 41; } { let (x, q) = (7, w); if x + q > 8 { break; } } } return x;
",
    );
}

#[test]
fn a_pattern() {
    both(
        "
3 5 @ match w + 1 { 90 => { x = 41; } x => { if x > 0 { continue; } } } } return x;
3 5 @ match w { 90 => { x = 41; } x => continue, } } return x;
3 5 @ match w + 1 { x if x > 90 => { x = 41; } x if x > 0 => { continue; } _ => { x = 42; } } } return x;
3 5 @ match E::V(w) { E::V(x) => { if x > 0 { continue; } } _ => { x = 41; } } } return x;
3 5 @ match Some(w) { Some(x) => { if x > 1 { break; } } None => { x = 41; } } } return x;
3 14 @ x = x + 3; match w + 1 { x => { if x > 0 { continue; } } } } return x;
",
    );
}

#[test]
fn a_block_and_a_region() {
    both(
        "
3 5 @ if w > 10 { x = 41; } { let x: i64 = x + -5; if w != x * 6 { continue; } } } return x;
3 5 @ if w > 10 { x = 41; } region { let x: i64 = 9; if x == 9 { continue; } } } return x;
3 5 @ if w > 10 { x = 41; } let q: i64 = { let x: i64 = 9; if x == 9 { continue; } 1 }; w = w + q; } return x;
3 5 @ let q: i64 = if w < 10 { let x: i64 = 9; if x == 9 { continue; } 1 } else { x = 41; 2 }; w = w + q; } return x;
",
    );
}

/// The counter of a `for`: the step before a `continue` reads the counter, not the binding. A
/// loop that never ends gives -1; the one with a region early, before the stack of regions is full.
#[test]
fn a_binding_that_hides_the_counter() {
    both(
        "
3 3 let mut n: i64 = 0; for w in 0..c { n = n + 1; if n > 90 { return -1; } if w <= 10 { let w: i64 = 50; if w == 50 { continue; } } n = n + 100; } return n;
3 3 let mut n: i64 = 0; for w in 0..c { n = n + 1; if w <= 10 { let w: i64 = -5; if n > 90 { return -1; } if w == -5 { continue; } } n = n + 100; } return n;
3 3 let mut n: i64 = 0; for w in 0..c { n = n + 1; if n > 90 { return -1; } if w <= 10 { let (w, q) = (50, 1); if w + q == 51 { continue; } } n = n + 100; } return n;
3 3 let mut n: i64 = 0; for w in 0..c { n = n + 1; if n > 90 { return -1; } match n + 100 { w => { if w > 50 { continue; } } } n = n + 100; } return n;
3 3 let mut n: i64 = 0; for w in 0..c { n = n + 1; if n > 90 { return -1; } { let w: i64 = 50; if w == 50 { continue; } } n = n + 100; } return n;
3 3 let mut n: i64 = 0; for w in 0..c { n = n + 1; if n > 30 { return -1; } region { let w: i64 = 50; if w == 50 { continue; } } n = n + 100; } return n;
5 3 let mut n: i64 = 0; for w in 0..c { n = n + 1; if w == 2 { let w: i64 = -5; if w == -5 { break; } } } return n;
3 9 let mut n: i64 = 0; for w in 0..c { for w in 0..5 { if w > 2 { continue; } n = n + 1; } } return n;
9 50 let mut x: i64 = 5; for x in 0..c { x = x + 1; if x > 2 { break; } } return x * 10;
",
    );
}

/// The exit of an inner loop sees the inner variable, the exit of the outer loop the outer one.
#[test]
fn nested_loops() {
    both(
        "
3 5 @ let mut v: i64 = 0; while v < 2 { v = v + 1; if v <= 10 { let x: i64 = x + -5; if v != x * 6 { continue; } } else { x = 41; } } } return x;
3 11 @ let mut v: i64 = 0; while v < 5 { v = v + 1; x = x + 1; if v > 1 { let x: i64 = 9; if x == 9 { break; } } } } return x;
// The inner loop ends with 102 three times, and the outer `x` stays 5.
3 5306 @ if w > 90 { x = 41; } let mut x: i64 = 100; let mut v: i64 = 0; while v < 5 { v = v + 1; x = x + 1; if v > 1 { let x: i64 = 9; if x == 9 { break; } } } y = y + x; if y > 0 { continue; } } return x * 1000 + y;
3 5306 @ if w > 90 { x = 41; } let mut x: i64 = 100; let mut v: i64 = 0; while v < 5 { v = v + 1; x = x + 1; if v > 1 { let x: i64 = 9; if x == 9 { break; } } } y = y + x; if y > 300 { x = 1; if x == 1 { break; } } } return x * 1000 + y;
// 5 + 3 * 45; the collapsed loop carries the outer `x`.
3 140 @ #[collapse] for i in 0..10 { x = x + i; } if x > 0 { let x: i64 = 2; if x == 2 { continue; } } } return x;
3 5 @ for x in 0..9 { if x > 2 { break; } } if w > 10 { x = 41; } } return x;
// The binding stands behind the inner loop.
3 5 @ let mut v: i64 = 0; while v < 2 { v = v + 1; } if w > 10 { x = 41; } let x: i64 = 9; if x == 9 { continue; } } return x;
",
    );
}

/// This row runs in the compiled library only.
#[test]
fn a_pattern_with_named_fields() {
    let table = "
3 5 @ match E::S { x: w } { E::S { x } => { if x > 0 { continue; } } _ => { x = 41; } } } return x;
";
    scope_rows::values(DECLS, &table.replace('@', HEAD));
}

/// The two variables have different types.
#[test]
fn another_type() {
    both(
        "
3 5 @ if w <= 10 { let x: f64 = 1.5; if x > 1.0 { continue; } } else { x = 41; } } return x;
3 5 @ if w <= 10 { let x: bool = w > 0; if x { continue; } } else { x = 41; } } return x;
3 5 @ if w <= 10 { let x: String = \"abc\"; if x.len() == 3 { continue; } } else { x = 41; } } return x;
3 5 @ if w <= 10 { let x: u64 = 9; if x == 9 { continue; } } else { x = 41; } } return x;
3 9 let mut x: u8 = 0; let mut w: i64 = 0; while w < c { w = w + 1; x = x + 3; if w <= 10 { let x: i64 = 700; if x == 700 { continue; } } } return x as i64;
",
    );
}

/// They were right before, and stay so.
#[test]
fn controls() {
    both(
        "
3 5 let mut x: i64 = 5; let mut w: i64 = c; if w <= 10 { let x: i64 = x + -5; if x > 100 { w = 0; } } else { x = 41; } return x;
3 500 @ if w <= 10 { let x: i64 = x + -5; y = y + x; } else { x = 41; } } return x * 100 + y;
3 515 @ if w <= 10 { let x: i64 = x + -5; if x > 100 { continue; } } else { x = 41; } y = y + x; } return x * 100 + y;
3 5 @ if w <= 10 { let z: i64 = x + -5; if w != z * 6 { continue; } } else { x = 41; } } return x;
3 14 @ x = x + 3; let x: i64 = 7; } return x;
3 8 @ if w == c { x = x + 3; break; } if w < 9 { continue; } } return x;
3 7 let mut x: i64 = c; let mut y: i64 = x; let mut w: i64 = 0; while w < 9 { w = w + 1; if w == 5 { break; } y = y + 1; x = 7; } return x;
",
    );
}

/// A `break` or a `continue` in a value-`if` that a condition of a loop body holds. The MLIR
/// text takes the loop of the exit from the loop around the condition.
#[test]
fn an_exit_in_the_value_if_of_a_condition_leaves_its_loop() {
    scope_rows::values(
        DECLS,
        "
0 604 let mut i: i64 = 0; let mut s: i64 = 0; while i < 10 { i = i + 1; if 2 == (if i > 3 { break; } else { 2 }) { s = s + i; } } return s * 100 + i;
0 1806 let mut i: i64 = 0; let mut s: i64 = 0; while i < 6 { i = i + 1; if 2 == (if i == 3 { continue; } else { 2 }) { s = s + i; } } return s * 100 + i;
0 6 let mut s: i64 = 0; for i in 0..10 { if 2 == (if i > 3 { break; } else { 2 }) { s = s + i; } } return s;
0 12 let mut s: i64 = 0; for i in 0..6 { if 2 == (if i == 3 { continue; } else { 2 }) { s = s + i; } } return s;
0 212 let mut s: i64 = 0; for j in 0..2 { let mut i: i64 = 0; while i < 10 { i = i + 1; if 2 == (if i > 3 { break; } else { 2 }) { s = s + i; } } s = s + 100; } return s;
",
    );
}
