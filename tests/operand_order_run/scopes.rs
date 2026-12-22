// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `let` hides a variable from the statements after it, not from an assignment before it: in an
//! operand, in a region, in a loop and in the guard of a match. A submodule of
//! `operand_order_run`.

use crate::common::project_parity::{assert_both, assert_refused};

fn both(before: &str, rows: &[(&str, &str, i64)]) {
    for (name, body, want) in rows {
        let main = format!(
            "enum E {{ A(i64), B }}\nfn g(x: i64, y: i64) -> i64 {{ return x * 10 + y; }}\n\
             fn score() -> i64 {{ {before} {body} }}"
        );
        assert_both(&format!("scope_{name}"), &main, &[], *want);
    }
}

/// The value of an assignment binds a local with the name of the assigned variable. Before, the
/// build let the variable share the value of `a`, so `a` changed with it.
#[test]
fn a_loop_target_is_carried_when_its_value_has_a_local_of_that_name() {
    let before = "let mut a: i64 = 2; let mut d: i64 = a; let mut b: i64 = 0; let mut c: i64 = 0;";
    let hidden = "d = if c > 0 { let d: i64 = 9; d + c } else { 0 };";
    let arm = "d = match c { 1 => { let d: i64 = 9; d }, _ => c, };";
    both(
        before,
        &[
            (
                "while",
                &format!("while c < 3 {{ c = c + 1; b = b + a; {hidden} }} return b * 10 + d;"),
                72,
            ),
            (
                "match",
                &format!("while c < 3 {{ c = c + 1; b = b + a; {arm} }} return b * 10 + d;"),
                63,
            ),
            (
                "range",
                &format!("for i in 0..3 {{ c = c + 1; b = b + a; {hidden} }} return b * 10 + d;"),
                72,
            ),
            (
                "each",
                &format!(
                    "let xs: array<i64> = [1, 2, 3]; for x in xs {{ c = x; b = b + a; {hidden} }} \
                     return b * 10 + d;"
                ),
                72,
            ),
            (
                "nested",
                &format!(
                    "while c < 3 {{ c = c + 1; let mut j: i64 = 0; while j < 2 {{ j = j + 1; \
                     b = b + a; {hidden} }} }} return b * 10 + d;"
                ),
                132,
            ),
            (
                "bound",
                "a = 5; for i in 0..a { c = c + 1; a = if c > 0 { let a: i64 = 2; a } else { 1 }; } \
                 return c * 10 + a;",
                52,
            ),
        ],
    );
}

/// A local of a loop body with the name of an outer variable is not the outer one.
#[test]
fn an_assignment_to_a_local_of_the_loop_body_stays_in_it() {
    let before = "let mut a: i64 = 2; let mut b: i64 = 1; let mut c: i64 = 0;";
    let start = "while c < 3 { c = c + 1; let mut a: i64 = 5;";
    let value = "if c != a { a = 7; 4 } else { 9 }";
    both(
        before,
        &[
            (
                "local_let",
                &format!("{start} let v = {value}; b = v; }} return a * 10 + b;"),
                24,
            ),
            (
                "local_assign",
                &format!("{start} b = {value}; }} return a * 10 + b;"),
                24,
            ),
            (
                "local_read",
                &format!("{start} b = {value}; b = b + a; }} return a * 100 + b;"),
                211,
            ),
        ],
    );
}

#[test]
fn an_assignment_before_a_let_of_that_name_reaches_the_later_operands() {
    let hides = "s = 5; let s: i64 = 9; s";
    both(
        "let mut s: i64 = 1;",
        &[
            (
                "if",
                &format!("return (if s > 0 {{ {hides} }} else {{ 0 }}) + s;"),
                14,
            ),
            ("block", &format!("return {{ {hides} }} + s;"), 14),
            (
                "argument",
                &format!("return g((if s > 0 {{ {hides} }} else {{ 0 }}), s);"),
                95,
            ),
            (
                "other_branch",
                "return (if s > 0 { s = 5; 2 } else { let s: i64 = 9; s }) + s;",
                7,
            ),
            (
                "condition",
                &format!("if (if s > 0 {{ {hides} }} else {{ 0 }}) == 9 {{ return s; }} return 0;"),
                5,
            ),
            (
                "arm",
                &format!("return (match s {{ 1 => {{ {hides} }}, _ => 0, }}) + s;"),
                14,
            ),
            (
                "pattern",
                "let o: Option<i64> = Some(3); \
                 return (match o { Some(k) => { s = k; 2 }, None => { let s: i64 = 1; s }, }) + s;",
                5,
            ),
            (
                "pattern_name",
                "let o: Option<i64> = None; \
                 return (match o { Some(s) => s, None => { s = 9; 0 }, }) + s;",
                9,
            ),
            (
                "branch_after",
                "return (if s > 5 { let s: i64 = 9; s } else { s = 5; 2 }) + s;",
                7,
            ),
            (
                "other_operand",
                "return { s = 5; 2 } * { let s: i64 = 3; s } + s;",
                11,
            ),
            (
                "tuple",
                "return (if s > 0 { s = 5; let (s, t) = (9, 1); s + t } else { 0 }) + s;",
                15,
            ),
            (
                "local",
                "return s + { let mut s: i64 = 3; s = s + 1; s } + s;",
                6,
            ),
            (
                "local_branch",
                "let r = s + (if s > 0 { let mut s: i64 = 3; s = s + 1; s } else { 0 }) + s; \
                 return s * 10 + r;",
                16,
            ),
        ],
    );
}

#[test]
fn a_region_gives_the_value_that_it_assigned_before_a_let() {
    both(
        "let mut r: i64 = 0;",
        &[
            (
                "region",
                "region { r = 7; let r: i64 = 1; let q: i64 = r; } return r;",
                7,
            ),
            (
                "region_twice",
                "region { r = 7; let r: i64 = 1; let r: i64 = 2; } return r;",
                7,
            ),
            (
                "region_inner",
                "region { r = 7; if r == 7 { let r: i64 = 1; } } return r;",
                7,
            ),
            (
                "region_tuple",
                "region { r = 7; let (r, w) = (1, 2); let q: i64 = w; } return r;",
                7,
            ),
            (
                "region_nested",
                "region { region { r = 7; let r: i64 = 4; let z: i64 = r; } r = r + 1; \
                 let r: i64 = 1; let q: i64 = r; } return r;",
                8,
            ),
            (
                "region_local",
                "region { let mut r: i64 = 3; r = r + 1; } return r;",
                0,
            ),
            (
                "region_local_used",
                "region { let mut t: i64 = 3; t = t + 1; r = t; } return r;",
                4,
            ),
        ],
    );
    let why = ["E6009", "region that assigns several outer variables"];
    let two = "fn score() -> i64 { let mut r: i64 = 0; let mut q: i64 = 1; \
               region { r = 7; q = 8; let q: i64 = 3; } return r * 10 + q; }";
    assert_refused("scope_region_two", two, &[], &why);
}

/// A store in an element goes through the handle of the array: it is no exit of the region, so a
/// region may store in several arrays.
#[test]
fn a_region_stores_in_several_arrays() {
    let two = "let mut a: array<i64> = [1, 2]; let mut b: array<i64> = [3, 4];";
    both(
        "",
        &[
            (
                "store_two",
                &format!("{two} region {{ a[0] = 5; b[0] = 6; }} return a[0] * 10 + b[0];"),
                56,
            ),
            (
                "store_loop",
                &format!(
                    "{two} let mut i: i64 = 0; while i < 2 {{ region {{ a[i] = 5; b[i] = 6; }} \
                     i = i + 1; }} return a[1] * 10 + b[1];"
                ),
                56,
            ),
            (
                "store_and_variable",
                &format!(
                    "{two} let mut c: i64 = 3; region {{ a[0] = 5; c = 6; }} return a[0] * 10 + c;"
                ),
                56,
            ),
            (
                "store_and_value",
                &format!("{two} let v: i64 = region {{ a[0] = 5; 3 }}; return a[0] * 10 + v;"),
                53,
            ),
        ],
    );
    let fixed =
        "fn score() -> i64 { let mut a: [i64; 2] = [1, 2]; region { a[0] = 5; } return a[0]; }";
    let why = ["E6009", "store in a fixed array inside"];
    assert_refused("scope_store_fixed", fixed, &[], &why);
}

#[test]
fn an_assignment_in_a_guard_reaches_the_arm_and_the_code_after_it() {
    both(
        "let mut s: i64 = 1;",
        &[
            (
                "guard",
                "return match s { k if (if k == 1 { s = 5; k } else { 0 }) == 1 => s, _ => 0, };",
                5,
            ),
            (
                "guard_false",
                "let r = match s { k if { s = 5; k } == 2 => 1, 1 => s, _ => 0, }; return r * 10 + s;",
                55,
            ),
            (
                "guard_not_reached",
                "let r = match s { 1 => 7, k if { s = 5; k } == 1 => 3, _ => 0, }; return r * 10 + s;",
                71,
            ),
            (
                "guard_two",
                "let r = match 4 { k if { s = s + 1; k } == 3 => 1, k if { s = s * 10; k } == 4 => 2, \
                 _ => 0, }; return r * 100 + s;",
                220,
            ),
            (
                "guard_above",
                "let r = match 4 { k if s == 5 => 1, k if { s = 5; k } == 9 => 2, _ => 3, }; \
                 return r * 10 + s;",
                35,
            ),
            (
                "guard_payload",
                "let o: Option<i64> = Some(6); \
                 let r = match o { Some(v) if { s = v; v } > 5 => s + v, Some(v) => 1, None => 0, }; \
                 return r * 10 + s;",
                126,
            ),
            (
                "guard_enum",
                "let e = E::A(3); \
                 let r = match e { E::A(v) if { s = v; v } == 3 => s, E::B => 1, _ => 0, }; \
                 return r * 10 + s;",
                33,
            ),
            (
                "guard_statement",
                "let mut t: i64 = 0; \
                 match s { k if { s = 5; k } == 1 => { t = s; }, _ => { t = 9; }, } return t;",
                5,
            ),
            (
                "guard_operand",
                "return (match s { k if { s = 5; k } == 1 => 2, _ => 0, }) + s;",
                7,
            ),
            (
                "guard_loop",
                "s = 0; let mut c: i64 = 0; while c < 3 { c = c + 1; \
                 let r = match c { k if { s = s + k; k } == 2 => 10, _ => 0, }; s = s + r; } return s;",
                16,
            ),
        ],
    );
}

/// The first arm that always matches is the one that runs. Before, the build gave the value of
/// the last arm.
#[test]
fn an_arm_that_always_matches_hides_the_arms_after_it() {
    for (name, arms, want) in [
        ("name", "k => k + 4, _ => 0,", 5),
        ("wildcard", "_ => 5, 1 => 7,", 5),
        ("second", "7 => 1, k => 5, _ => 0,", 5),
    ] {
        let main = format!("fn score() -> i64 {{ let s: i64 = 1; return match s {{ {arms} }}; }}");
        assert_both(&format!("scope_always_{name}"), &main, &[], want);
    }
}
