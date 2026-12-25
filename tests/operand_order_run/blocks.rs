// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The scope of a block that gives a value, of a `region` and of a `match` arm: an assignment to
//! a local stays in it, and one to an outer variable leaves it. A submodule of
//! `operand_order_run`.

use crate::common::project_parity::assert_both;

fn both(rows: &[(&str, &str, i64)]) {
    for (name, body, want) in rows {
        let main = format!("fn score() -> i64 {{ let mut s: i64 = 1; {body} }}");
        assert_both(&format!("block_{name}"), &main, &[], *want);
    }
}

#[test]
fn an_assignment_to_a_local_of_a_block_value_stays_in_it() {
    both(&[
        (
            "if",
            "let v = { let mut s: i64 = 3; if s > 0 { s = 4; } s }; return s * 10 + v;",
            14,
        ),
        (
            "while",
            "let v = { let mut s: i64 = 0; while s < 3 { s = s + 1; } s }; return s * 10 + v;",
            13,
        ),
        (
            "for",
            "let v = { let mut s: i64 = 0; for i in 0..3 { s = s + 1; } s }; return s * 10 + v;",
            13,
        ),
        (
            "match",
            "let v = { let mut s: i64 = 3; match s { 3 => { s = 4; }, _ => { s = 5; }, } s }; return s * 10 + v;",
            14,
        ),
        (
            "narrow",
            "let v = { let mut s: u8 = 250; if s > 0 { s = s + 10; } s as i64 }; return s * 10 + v;",
            14,
        ),
        (
            "arm",
            "let v = match 5 { k => { let mut s: i64 = k; if s > 0 { s = 6; } s }, }; return s * 10 + v;",
            16,
        ),
        (
            "loop",
            "let mut n: i64 = 0; while n < 2 { n = n + 1; let v = { let mut s: i64 = 3; if n > 1 { s = 4; } s }; } return s;",
            1,
        ),
    ]);
}

#[test]
fn an_assignment_to_an_outer_variable_leaves_a_block_value() {
    both(&[
        (
            "let",
            "let v = { let k = { s = 4; 2 }; s }; return s * 10 + v;",
            44,
        ),
        (
            "let_if",
            "let v = { let k = if s > 0 { s = 4; 2 } else { 0 }; k + s }; return s * 10 + v;",
            46,
        ),
        (
            "deep_if",
            "let v = { let k: i64 = 2; if s > 0 { s = 4; } k + s }; return s * 10 + v;",
            46,
        ),
        (
            // Under 256, the score is the exit status; a lost assignment gives 42.
            "let_tuple",
            "let (a, b) = { s = 6; (1, 2) }; return s * 30 + a * 10 + b;",
            192,
        ),
        (
            "let_tuple_if",
            "let (a, b) = if s > 0 { s = 6; (1, 2) } else { (3, 4) }; return s * 30 + a * 10 + b;",
            192,
        ),
        (
            "let_tuple_match",
            "let (a, b) = match s { 1 => { s = 6; (1, 2) }, _ => { (3, 4) }, }; return s * 30 + a * 10 + b;",
            192,
        ),
        (
            "two",
            "let v = { let k = { s = 4; 2 }; let j = { s = s + 1; k }; j + s }; return s * 10 + v;",
            57,
        ),
        // The tail emits nothing: the exits of the `if` must not come back.
        (
            "after_if",
            "let t: i64 = 3; let v = { if t > 8 { s = 2; } s = 6; t }; return s * 10 + v;",
            63,
        ),
        (
            "after_if_branch",
            "let t: i64 = 3; let v = if t > 0 { if t > 8 { s = 2; } s = 6; t } else { 0 }; return s * 10 + v;",
            63,
        ),
        (
            "after_if_tail",
            "let t: i64 = 3; let v = { if t > 8 { s = 2; } s = t; 5 }; return s * 10 + v;",
            35,
        ),
        // `mindc test` ran a value with a written type on a copy of the variables.
        (
            "typed",
            "let mut u: u32 = 1; u = (match 1 { _ => { s = 3; 2 }, }); return s * 10 + u as i64;",
            32,
        ),
    ]);
}

#[test]
fn the_value_of_a_let_that_hides_a_variable_still_assigns_it() {
    both(&[
        (
            "region_let",
            "region { let s: i64 = if s == 1 { s = 7; 1 } else { 2 }; } return s;",
            7,
        ),
        (
            "region_block",
            "region { let s: i64 = { s = 7; 1 }; let q: i64 = s; } return s;",
            7,
        ),
        (
            "region_tuple",
            "region { let (s, q) = ({ s = 6; 1 }, 2); } return s;",
            6,
        ),
        (
            "region_assign",
            "let mut q: i64 = 0; region { let k: i64 = { s = 7; 1 }; let z: i64 = k; } return s;",
            7,
        ),
        // A region that ends with an `if` gives no value, so it may be the last statement.
        (
            "region_last_if",
            "if s > 0 { region { s = 5; if s > 2 { let q: i64 = s; } } } return s;",
            5,
        ),
        // The loop variable and the name of a pattern are no outer variables.
        (
            "region_loop",
            "let i: i64 = 4; region { for i in 0..2 { i = i + 1; } s = 8; } return s * 10 + i;",
            84,
        ),
        (
            "guard_name",
            "let k: i64 = 9; let o: Option<i64> = Some(5); \
          let v = match o { Some(k) if { k = k + 1; k } == 6 => 1, _ => 0, }; return k * 10 + v;",
            91,
        ),
    ]);
}

/// The arms are nested in the build: the name of a false guard was read by the arms after it.
#[test]
fn the_name_of_a_guarded_arm_ends_with_it() {
    both(&[
        (
            "arm_read",
            "return match 7 { s if s > 9 => 0, _ => s, };",
            1,
        ),
        (
            "arm_assign",
            "let v = match 7 { s if s > 9 => 0, _ => { s = 5; 1 }, }; return s * 10 + v;",
            51,
        ),
        (
            "arm_payload",
            "let o: Option<i64> = Some(6); return match o { Some(s) if s > 9 => 0, Some(k) => k + s, None => 9, };",
            7,
        ),
        (
            "arm_scrutinee",
            "return match s + 1 { s if s > 9 => 0, 2 => 4, _ => 9, };",
            4,
        ),
        (
            "arm_guard",
            "return match 7 { s if s > 9 => 0, k if s == 1 => k, _ => 9, };",
            7,
        ),
    ]);
}

/// A `let` in the body of a `while` gives its type to its own scope only.
#[test]
fn a_type_ends_with_the_body_of_a_while() {
    both(&[
        (
            "type_after",
            "let a: i64 = s + 499; let mut q: i64 = 0; while q < 1 { q = 2; let a: u8 = 1; } return a + 1 - 400;",
            101,
        ),
        (
            "type_block",
            "let r = { let a: i64 = s + 499; let mut q: i64 = 0; while q < 1 { q = 2; let a: u8 = 1; } a + 1 }; return r - 400;",
            101,
        ),
        (
            "while_type",
            "let mut i: i64 = 0; let s: i64 = 200; while i < 1 { i = i + 1; let s: u8 = 7; } return (s + 100) / 2;",
            150,
        ),
        (
            "while_type_wide",
            "let s: u64 = 0 - 1; let mut i: i64 = 0; while i < 1 { i = i + 1; let s: i64 = 7; } if s > 5 { return 1; } return 0;",
            1,
        ),
    ]);
}
