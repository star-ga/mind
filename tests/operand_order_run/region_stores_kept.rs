// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A store of a `region` in a fixed array from outside it stays valid when the text of the
//! function shows that no code after the region can read the stored value: a `let` or a parameter
//! binds the array, inside each loop around the region or written whole in each turn before a
//! read; nothing borrows it; and each later read of that binding stands after a write of the whole
//! array, after code that returns around the region, in another branch or arm, or asks for an
//! element that the region does not store in. A submodule of `operand_order_run`.
//! Mutants in `region_reads.rs`, each condition taken out: the scope of a name, `own`, `taken`,
//! `cut`, `turn`, `limit`, `excluded`, the element test, the read test of `no_later_turn_reads`
//! and the break test of `list`. A row here or in `region_stores_near.rs` is red.

use super::region_stores::{OUTER, READ, all_right, refused};
use crate::common::project_parity::assert_refused;

#[test]
fn a_store_that_only_the_region_reads_is_right() {
    let read = "r = a[0] * 10 + a[1];";
    let region =
        |code: &str| format!("{OUTER} let mut r: i64 = 0; region {{ {code} {read} }} return r;");
    let rows = [
        ("if", region("if c > 0 { a[0] = 5; }"), 52),
        ("else", region("if c > 1 { } else { a[0] = 5; }"), 52),
        (
            "match",
            region("match c { 1 => { a[0] = 5; }, _ => { }, }"),
            52,
        ),
        ("for", region("for i in 0..2 { a[i] += 4; }"), 56),
        (
            "while",
            region("let mut i: i64 = 0; while i < 2 { a[i] = 5; i = i + 1; }"),
            55,
        ),
        (
            "value",
            region("let v: i64 = if c > 0 { a[0] = 5; 3 } else { 4 };"),
            52,
        ),
        (
            "local",
            region("if c > 0 { a[0] = { let mut z: i64 = 0; z = 5; z }; }"),
            52,
        ),
        (
            "nested",
            region("region { if c > 0 { a[0] = 5; } r = a[0]; }").replace(read, ""),
            5,
        ),
        (
            "last",
            format!("{OUTER} region {{ if c > 0 {{ a[0] = 5; }} a[0] }}"),
            5,
        ),
        (
            "before",
            format!("{OUTER} return a[0] + region {{ if c > 0 {{ a[0] = 5; }} a[0] }};"),
            6,
        ),
        (
            "unread",
            format!("{OUTER} region {{ if c > 0 {{ a[0] = 5; }} }} return 1;"),
            1,
        ),
        (
            "array_of_the_turn",
            "let mut r: i64 = 0; for j in 0..2 { let mut a: [i64; 2] = [1, 2]; \
             region { if j == 0 { a[0] = 5; } r = r + a[0]; } } return r;"
                .into(),
            6,
        ),
    ];
    let rows: Vec<_> = rows.iter().map(|(n, b, w)| (*n, b.as_str(), *w)).collect();
    all_right("region_store_kept", "", &rows);
}

/// Code that takes the value before the region, or writes it anew after it, reads no lost store.
#[test]
fn a_store_that_no_later_read_can_see_is_right() {
    let store = "region { if c > 0 { a[0] = 5; } r = r + a[0]; }";
    let after = |code: &str| format!("{OUTER} let mut r: i64 = 0; {store} {code}");
    let copy = format!("{OUTER} let mut r: i64 = 0; let b: [i64; 2] = a; {store} return r + b[0];");
    let rows = [
        ("copy_before", copy, 6),
        ("parameter", "return par([1, 2], 1);".to_string(), 5),
        ("write", after("a = [8, 9]; return r;"), 5),
        ("write_read", after("a = [8, 9]; return r + a[0];"), 13),
        ("new_let", after("let a: i64 = 7; return r + a;"), 12),
        (
            "new_let_array",
            after("let a: [i64; 2] = [8, 9]; return r + a[1];"),
            14,
        ),
        (
            "returns",
            format!("{OUTER} region {{ if c > 0 {{ a[0] = 5; return a[0] * 10 + 3; }} }} {READ}"),
            53,
        ),
    ];
    let rows: Vec<_> = rows.iter().map(|(n, b, w)| (*n, b.as_str(), *w)).collect();
    let decls = "fn par(a: [i64; 2], c: i64) -> i64 { let mut r: i64 = 0; \
                 region { if c > 0 { a[0] = 5; } r = a[0]; } return r; }\n";
    all_right("region_store_unread", decls, &rows);
}

/// The read stands where no run reaches it after the store, asks for another element, or is a
/// read of another binding of the name.
#[test]
fn a_store_behind_another_path_is_right() {
    let region = "region { if c > 0 { a[0] = 5; } a[0] }";
    let outer = |code: &str| format!("{OUTER} {code}");
    let turns = |code: &str| format!("{OUTER} let mut r: i64 = 0; {code} return r;");
    let rows = [
        (
            "else_branch",
            outer(&format!(
                "let r: i64 = if c > 1 {{ {region} }} else {{ a[0] }}; return r;"
            )),
            1,
        ),
        (
            "then_branch",
            outer(&format!(
                "let r: i64 = if c == 1 {{ {region} }} else {{ a[0] }}; return r;"
            )),
            5,
        ),
        (
            "arm",
            outer(&format!(
                "let r: i64 = match c {{ 1 => {region}, _ => a[0] }}; return r;"
            )),
            5,
        ),
        (
            "returns_around",
            outer(&format!(
                "if c == 1 {{ let r: i64 = {region}; return r; }} return a[0];"
            )),
            5,
        ),
        (
            "returns_in_loop",
            outer(&format!(
                "for j in 0..2 {{ if j == 0 {{ let r: i64 = {region}; return r; }} }} \
                 return a[0] * 100;"
            )),
            5,
        ),
        (
            "for_name",
            format!(
                "let mut s: i64 = 0; for a in 0..2 {{ s = s + a; }} {OUTER} \
                 let r: i64 = {region}; return r + s;"
            ),
            6,
        ),
        (
            "pattern_name",
            outer(&format!(
                "let r: i64 = {region}; return r + match c {{ 4 => 1, a => a + 3 }};"
            )),
            9,
        ),
        (
            "block_name",
            format!(
                "if 0 > 1 {{ let a: i64 = 3; return a; }} {OUTER} let r: i64 = {region}; return r;"
            ),
            5,
        ),
        (
            "inner_name",
            outer(
                "if c > 0 { let mut a: [i64; 2] = [7, 8]; region { if c > 0 { a[0] = 5; } } } \
                 return a[0];",
            ),
            1,
        ),
        (
            "whole_each_turn",
            turns(
                "for j in 0..2 { a = [1, 2]; let q: i64 = region { if j == 1 { a[0] = 5; } a[0] }; \
                 r = r + q; }",
            ),
            6,
        ),
        (
            "whole_in_inner_loop",
            turns(&format!(
                "for k in 0..2 {{ for j in 0..2 {{ a = [1, 2]; let q: i64 = {region}; \
                 r = r + q; }} }}"
            )),
            20,
        ),
        (
            "element_after",
            outer(&format!("let r: i64 = {region}; a[1] = 9; return r;")),
            5,
        ),
        (
            "element_compound_after",
            outer(&format!(
                "let r: i64 = {region}; a[1] += 9; return r + a[1];"
            )),
            16,
        ),
        (
            "other_element",
            outer(&format!("let r: i64 = {region}; return r + a[1];")),
            7,
        ),
    ];
    let rows: Vec<_> = rows.iter().map(|(n, b, w)| (*n, b.as_str(), *w)).collect();
    all_right("region_store_path", "", &rows);
}

/// Near each form above, a program that reads the stored value.
#[test]
fn a_store_that_another_path_reads_is_refused() {
    let store = "region { if c > 0 { a[0] = 5; } }";
    for (name, body, right) in [
        (
            "branch_of_a_later_turn",
            format!("for j in 0..2 {{ if j == 0 {{ {store} }} else {{ r = a[0]; }} }} return r;"),
            5,
        ),
        (
            "after_the_match",
            format!("match c {{ 1 => {{ {store} }}, _ => {{ }}, }} return a[0];"),
            5,
        ),
        (
            "loop_inside_the_return",
            format!(
                "if c > 0 {{ for j in 0..2 {{ region {{ if j == 0 {{ a[0] = 5; }} \
                 r = r + a[0]; }} }} return r; }} return 0;"
            ),
            10,
        ),
        (
            "read_before_the_write",
            format!("for j in 0..2 {{ r = r + a[0]; a = [1, 2]; {store} }} return r;"),
            6,
        ),
        (
            "write_of_some_turns",
            format!(
                "for j in 0..2 {{ if j > 5 {{ a = [1, 2]; }} region {{ if j == 0 {{ a[0] = 5; }} }} \
                 r = r + a[0]; }} return r;"
            ),
            10,
        ),
        (
            "write_of_the_old_value",
            format!(
                "for j in 0..2 {{ a = [a[0], 2]; region {{ if j == 0 {{ a[0] = 5; }} }} \
                 r = r + a[0]; }} return r;"
            ),
            10,
        ),
        (
            "read_of_the_outer_loop",
            format!(
                "for k in 0..2 {{ r = r + a[0]; for j in 0..2 {{ a = [1, 2]; {store} }} }} return r;"
            ),
            6,
        ),
        (
            "read_of_the_loop_condition",
            format!("while a[0] < 5 && r < 3 {{ a = [1, 2]; {store} r = r + 1; }} return r;"),
            1,
        ),
        (
            "index_of_the_run",
            "region { if c > 0 { a[c] = 5; } } return a[1];".into(),
            5,
        ),
        (
            "read_at_an_index_of_the_run",
            format!("{store} return a[c - 1];"),
            5,
        ),
    ] {
        let main = format!("fn score() -> i64 {{ {OUTER} let mut r: i64 = 0; {body} }}");
        let at = if body.contains("a[c] = 5") {
            "a[c] = 5"
        } else {
            "a[0] = 5"
        };
        refused(&format!("path_{name}"), &main, at, right);
    }
}

/// The refusal is the whole answer also in a module with a `trait` or a closure.
#[test]
fn a_refusal_beside_a_trait_or_a_closure_ends_clean() {
    let body =
        format!("fn score() -> i64 {{ {OUTER} region {{ if c > 0 {{ a[0] = 5; }} }} {READ} }}");
    let others = [
        ("trait", "trait T { fn v(self) -> i64 }\n"),
        (
            "closure",
            "fn h(c: i64) -> i64 { let f = |c; a: i64| -> i64 { a + c }; return f(1); }\n",
        ),
    ];
    // `mindc test` takes no trait, so only the build is asked.
    let why = ["E6009", "a new array that a loop fills"];
    for (name, other) in others {
        let main = format!("{other}{body}");
        assert_refused(&format!("region_store_beside_{name}"), &main, &[], &why);
    }
}

#[test]
fn a_store_that_later_code_may_miss_is_refused() {
    let region = "region { if c > 0 { a[0] = 5; } r = r + a[0]; }";
    let sum = "fn sum(a: [i64; 2]) -> i64 { return a[0] + a[1]; }\n";
    for (name, body, right) in [
        ("end", format!("{region} return r + a[0];"), 10),
        ("end_argument", format!("{region} return sum(a);"), 7),
        (
            "end_nested",
            format!("region {{ {region} r = r + a[0]; }} return r;"),
            10,
        ),
        (
            "turn",
            "for j in 0..2 { region { if j == 0 { a[0] = 5; } r = r + a[0]; } } return r;".into(),
            10,
        ),
        (
            "turn_condition",
            "while a[0] < 5 { region { if c > 0 { a[0] = 5; } } r = r + 1; } return r;".into(),
            1,
        ),
        // `mindc test` takes a copy for this borrow, so it gives 6.
        (
            "borrowed",
            format!("let s = &a; {region} return r + s[0];"),
            6,
        ),
        (
            "element_write",
            format!("{region} a[1] = 9; return r + a[0];"),
            10,
        ),
        (
            "write_in_if",
            format!("{region} if c > 1 {{ a = [8, 9]; }} return r + a[0];"),
            10,
        ),
        (
            "write_in_loop",
            format!("{region} for j in 0..0 {{ a = [8, 9]; }} return r + a[0];"),
            10,
        ),
        (
            "write_of_itself",
            format!("{region} a = [a[0], 9]; return r + a[0];"),
            10,
        ),
        (
            "after_the_if",
            format!("if c > 0 {{ {region} }} else {{ r = 1; }} return r + a[0];"),
            10,
        ),
        (
            "leaves_by_break",
            "while r < 1 { region { if c > 0 { a[0] = 5; } if c > 0 { r = 1; } \
             if c > 0 { break; } } return 7; } return a[0] * 10 + a[1];"
                .into(),
            52,
        ),
    ] {
        let main = format!("{sum}fn score() -> i64 {{ {OUTER} let mut r: i64 = 0; {body} }}");
        refused(&format!("kept_{name}"), &main, "a[0] = 5", right);
    }
    let parameter = |body: &str| {
        format!(
            "fn f(a: [i64; 2], c: i64) -> i64 {{ {body} }}\n\
             fn score() -> i64 {{ return f([1, 2], 1); }}"
        )
    };
    let count = "let mut r: i64 = 0; \
                 for j in 0..2 { if j > 5 { let a: [i64; 2] = [0, 0]; r = a[0]; } \
                 region { if j == 0 { a[0] = 5; } r = r + a[0]; } } return r;";
    refused("kept_count", &parameter(count), "a[0] = 5", 10);
    let turns = parameter(
        "let mut r: i64 = 0; for j in 0..2 { region { if j == 0 { a[0] = 5; } r = r + a[0]; } } \
         return r;",
    );
    refused("kept_parameter_turn", &turns, "a[0] = 5", 10);
    let main =
        format!("fn score() -> i64 {{ {OUTER} region {{ if c > 0 {{ a[0] = 5; }} }} {READ} }}");
    refused("kept_read", &main, "a[0] = 5", 52);
}
