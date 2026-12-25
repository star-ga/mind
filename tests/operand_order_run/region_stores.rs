// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A store in a fixed array makes a new value of the array. The code after a `region` cannot
//! read it, so a store in a fixed array from outside the region is refused (E6009) at every
//! depth, at the place of the store. An array of the region itself, and a store in memory
//! (`array<T>`, a field), are right. `region_stores_kept.rs` has the stores that no later code
//! can miss. A submodule of `operand_order_run`.
//!
//! Mutants: no refusal in `array_store` of `lower_entry.rs`: every row of the refusals is red.
//! No filter `local` in `outer_stores`: the rows of the own arrays are red. No filter `whole`:
//! the row `whole` is red. No `hides` in `block_value.rs`: the rows of the hidden arrays are red.

use crate::common::project_parity::{assert_both, assert_refused, eval_passes};

pub(super) const OUTER: &str = "let c: i64 = 1; let mut a: [i64; 2] = [1, 2];";
pub(super) const READ: &str = "return a[0] * 10 + a[1];";
/// Stores whose value or index has a local that the code of it assigns, and the result.
const WITH_LOCAL: [(&str, &str, i64); 4] = [
    ("local", "a[0] = { let mut z: i64 = 0; z = 5; z }", 52),
    (
        "loop",
        "a[0] = { let mut z: i64 = 0; for i in 0..3 { z = z + i; } z }",
        32,
    ),
    ("local_add", "a[0] += { let mut z: i64 = 0; z = 4; z }", 52),
    ("local_index", "a[{ let mut z: i64 = 0; z = 1; z }] = 5", 15),
];

/// The build refuses the program at `store`; `mindc test` gives `right`.
pub(super) fn refused(name: &str, main: &str, store: &str, right: i64) {
    let stem = format!("region_store_{name}");
    let at = main.find(store).expect("the store stands in the program");
    assert_eq!(main.matches(store).count(), 1, "{stem}: one store");
    let span = format!("at source span {at}..{}", at + store.len());
    let why = ["E6009", "a new array that a loop fills", span.as_str()];
    assert_refused(&stem, main, &[], &why);
    let (ok, log) = eval_passes(&stem, main, &[], right);
    assert!(ok, "{stem}: mindc test must give {right}:\n{log}");
}

/// `rows` as functions of one program: the score is 200, or the number of the first wrong row.
pub(super) fn all_right(stem: &str, decls: &str, rows: &[(&str, &str, i64)]) {
    let mut main = decls.to_string();
    let mut score = String::new();
    for (at, (_, body, want)) in rows.iter().enumerate() {
        let at = at + 1;
        main.push_str(&format!("fn row_{at}() -> i64 {{ {body} }}\n"));
        score.push_str(&format!("if row_{at}() != {want} {{ return {at}; }} "));
    }
    main.push_str(&format!("fn score() -> i64 {{ {score}return 200; }}"));
    let names: Vec<_> = rows.iter().map(|(name, ..)| *name).collect();
    println!("{stem}: the exit status is the number of the first wrong row of {names:?}");
    assert_both(stem, &main, &[], 200);
}

/// Each place of a region: the store was lost there with no message.
#[test]
fn a_store_in_an_outer_fixed_array_is_refused_at_every_depth() {
    let places = [
        ("direct", "a[0] = 5;", 52),
        ("if", "if c > 0 { a[0] = 5; }", 52),
        ("else", "if c > 1 { } else { a[0] = 5; }", 52),
        ("else_if", "if c > 1 { } else if c > 0 { a[0] = 5; }", 52),
        ("match", "match c { 1 => { a[0] = 5; }, _ => { }, }", 52),
        ("wildcard", "match c { 2 => { }, _ => { a[0] = 5; }, }", 52),
        ("for", "for i in 0..1 { a[0] = 5; }", 52),
        (
            "while",
            "let mut i: i64 = 0; while i < 2 { a[0] = 5; i = i + 1; }",
            52,
        ),
        ("break", "while true { a[0] = 5; break; }", 52),
        (
            "each",
            "let xs: array<i64> = [3, 4]; for x in xs { a[0] = 5; }",
            52,
        ),
        ("block", "{ a[0] = 5; }", 52),
        (
            "block_local",
            "{ let mut z: i64 = 0; z = 1; a[0] = 5; }",
            52,
        ),
        (
            "value",
            "let v: i64 = if c > 0 { a[0] = 5; 3 } else { 4 }; let w: i64 = v;",
            52,
        ),
        (
            "condition",
            "if (if c > 0 { a[0] = 5; 1 } else { 0 }) == 1 { let q: i64 = 1; }",
            52,
        ),
        ("region", "region { if c > 0 { a[0] = 5; } }", 52),
        (
            "three",
            "for i in 0..2 { if i > 0 { match c { 1 => { a[0] = 5; }, _ => { }, } } }",
            52,
        ),
        (
            "hidden_after",
            "if c > 0 { a[0] = 5; } let a: [i64; 2] = [8, 9]; let t: i64 = a[0];",
            52,
        ),
    ];
    for (name, body, right) in places {
        let main = format!("fn score() -> i64 {{ {OUTER} region {{ {body} }} {READ} }}");
        refused(name, &main, "a[0] = 5", right);
    }
}

/// The region stands in another place of the function, or gives a value.
#[test]
fn a_store_is_refused_wherever_the_region_stands() {
    let region = "region { if c > 0 { a[0] = 5; } }";
    for (name, body, right) in [
        ("in_if", format!("if c > 0 {{ {region} }} {READ}"), 52),
        ("in_for", format!("for j in 0..2 {{ {region} }} {READ}"), 52),
        (
            "in_match",
            format!("match c {{ 1 => {{ {region} }}, _ => {{ }}, }} {READ}"),
            52,
        ),
        (
            "is_value",
            "let v: i64 = region { if c > 0 { a[0] = 5; } 3 }; return a[0] * 10 + v;".into(),
            53,
        ),
        (
            "is_operand",
            "return region { if c > 0 { a[0] = 5; } 3 } + a[0];".into(),
            8,
        ),
        (
            "with_variable",
            format!("let mut r: i64 = 0; region {{ if c > 0 {{ a[0] = 5; r = 4; }} }} {READ}"),
            52,
        ),
    ] {
        let main = format!("fn score() -> i64 {{ {OUTER} {body} }}");
        refused(name, &main, "a[0] = 5", right);
    }
    let middle = "fn score() -> i64 { let c: i64 = 1; let mut r: i64 = 0; region { \
                  let mut a: [i64; 2] = [1, 2]; region { if c > 0 { a[0] = 5; } } r = a[0]; } \
                  return r; }";
    refused("of_outer_region", middle, "a[0] = 5", 5);
    let turn = "fn score() -> i64 { let c: i64 = 1; let mut s: i64 = 0; for j in 0..2 { \
                let mut a: [i64; 2] = [1, 2]; region { if c > 0 { a[0] = 5; } } s = s + a[0]; } \
                return s; }";
    refused("of_loop_body", turn, "a[0] = 5", 10);
}

/// Each way to write a store, and each kind of the array.
#[test]
fn every_form_of_a_store_and_of_the_array_is_refused() {
    let plain = [
        ("add", "a[0] += 4", 52),
        ("sub", "a[0] -= 1", 2),
        ("mul", "a[0] *= 5", 52),
        ("rem", "a[0] %= 1", 2),
        ("and", "a[0] &= 0", 2),
        ("or", "a[0] |= 4", 52),
        ("xor", "a[0] ^= 4", 52),
        ("shl", "a[0] <<= 2", 42),
        ("shr", "a[0] >>= 1", 2),
        ("index", "a[c] = 5", 15),
    ];
    for (name, store, right) in plain.into_iter().chain(WITH_LOCAL) {
        let region = format!("region {{ if c > 0 {{ {store}; }} }}");
        let main = format!("fn score() -> i64 {{ {OUTER} {region} {READ} }}");
        refused(name, &main, store, right);
    }
    let swap = format!(
        "fn score() -> i64 {{ {OUTER} region {{ if c > 0 {{ let t: i64 = a[0]; a[0] = a[1]; \
         a[1] = t; }} }} {READ} }}"
    );
    refused("swap", &swap, "a[0] = a[1]", 21);
    for (name, array, value, read) in [
        ("u8", "a: [u8; 2] = [1, 2]", "5", "a[0] as i64"),
        ("i32", "a: [i32; 2] = [1, 2]", "5", "a[0] as i64"),
        ("u64", "a: [u64; 2] = [1, 2]", "5", "a[0] as i64"),
        ("f64", "a: [f64; 2] = [1.0, 2.0]", "5.0", "a[0] as i64"),
        ("no_type", "a = [1, 2]", "5", "a[0]"),
        ("alias", "a: V = [1, 2]", "5", "a[0]"),
        ("tensor", "a: tensor<i64[2]> = [1, 2]", "5", "a[0]"),
        ("call", "a: [i64; 2] = mk()", "5", "a[0]"),
        ("run_time", "a: [i64; 2] = [c, c]", "5", "a[0]"),
    ] {
        let store = format!("a[0] = {value}");
        let main = format!(
            "type V = [i64; 2];\nfn mk() -> [i64; 2] {{ return [1, 2]; }}\n\
             fn score() -> i64 {{ let c: i64 = 1; let mut {array}; \
             region {{ if c > 0 {{ {store}; }} }} return {read}; }}"
        );
        refused(name, &main, &store, 5);
    }
    let param = "fn f(a: [i64; 2], c: i64) -> i64 { region { if c > 0 { a[0] = 5; } } \
                 return a[0] * 10 + a[1]; }\nfn score() -> i64 { return f([1, 2], 1); }";
    refused("parameter", param, "a[0] = 5", 52);
}

#[test]
fn an_array_of_the_region_and_a_store_in_memory_are_right() {
    let own = |code: &str| {
        format!(
            "let c: i64 = 1; let mut r: i64 = 0; region {{ let mut b: [i64; 2] = [1, 2]; {code} \
             r = b[0] * 10 + b[1]; }} return r;"
        )
    };
    let memory = |code: &str| {
        format!(
            "let c: i64 = 1; let mut a: array<i64> = [1, 2]; region {{ {code} }} \
             return a[0] * 10 + a[1];"
        )
    };
    let hidden = |code: &str| {
        format!("{OUTER} let mut r: i64 = 0; region {{ {code} }} return r * 10 + a[0];")
    };
    let field = |code: &str| {
        format!(
            "let c: i64 = 1; let mut s: S = S {{ a: [1, 2], v: [3, 4] }}; region {{ {code} }} \
             return s.a[0] * 10 + s.v[0];"
        )
    };
    let rows = [
        ("own_if", own("if c > 0 { b[0] = 5; }"), 52),
        ("own_for", own("for i in 0..2 { b[i] = 5; }"), 55),
        ("own_add", own("for i in 0..2 { b[i] += 4; }"), 56),
        (
            "own_while",
            own("let mut i: i64 = 0; while i < 2 { b[i] = 5; i = i + 1; }"),
            55,
        ),
        (
            "own_match",
            own("match c { 1 => { b[0] = 5; }, _ => { }, }"),
            52,
        ),
        (
            "own_three",
            own("for i in 0..2 { if i > 0 { match c { 1 => { b[0] = 5; }, _ => { }, } } }"),
            52,
        ),
        (
            "hides_let",
            hidden("let mut a: [i64; 2] = [3, 4]; if c > 0 { a[0] = 5; } r = a[0];"),
            51,
        ),
        (
            "hides_in_if",
            hidden(
                "if c > 0 { let mut a: [i64; 2] = [3, 4]; for i in 0..2 { a[i] = 5; } r = a[0]; }",
            ),
            51,
        ),
        (
            "copy",
            hidden("let mut b: [i64; 2] = a; if c > 0 { b[0] = 5; } r = b[0];"),
            51,
        ),
        ("read", hidden("for i in 0..2 { r = r + a[i]; }"), 31),
        ("memory", memory("a[0] = 5;"), 52),
        ("memory_if", memory("if c > 0 { a[0] = 5; }"), 52),
        ("memory_for", memory("for i in 0..2 { a[i] += 4; }"), 56),
        (
            "memory_match",
            memory("match c { 1 => { a[0] = 5; }, _ => { }, }"),
            52,
        ),
        (
            "memory_nested",
            memory("region { while a[0] < 5 { a[0] = a[0] + 1; } }"),
            52,
        ),
        (
            "memory_value",
            memory("let mut q: i64 = 0; if c > 0 { a[0] = { q = 5; 3 } + q; }"),
            82,
        ),
        (
            "memory_last",
            "let c: i64 = 1; let mut r: i64 = 0; let mut a: array<i64> = [1, 2]; \
             if c > 0 { region { r = 4; a[0] = 5; } } return a[0] * 10 + r;"
                .into(),
            54,
        ),
        ("field", field("if c > 0 { s.a[0] = 5; }"), 53),
        ("field_memory", field("if c > 0 { s.v[0] = 5; }"), 15),
        (
            "whole",
            format!("{OUTER} region {{ a = [5, 6]; if c > 0 {{ a[1] = 7; }} }} return sum(a);"),
            12,
        ),
        (
            "outside",
            format!(
                "{OUTER} for i in 0..2 {{ let v: i64 = region {{ let t: i64 = 5; t }}; \
                 a[i] = v; }} {READ}"
            ),
            55,
        ),
    ];
    let rows: Vec<_> = rows.iter().map(|(n, b, w)| (*n, b.as_str(), *w)).collect();
    let decls = "struct S { a: [i64; 2], v: array<i64> }\n\
                 fn sum(a: [i64; 2]) -> i64 { return a[0] + a[1]; }\n\
                 fn param(a: [i64; 2], c: i64) -> i64 { let mut r: i64 = 0; region { \
                 let mut a: [i64; 2] = [3, 4]; if c > 0 { a[0] = 5; } r = a[0]; } \
                 return r * 10 + a[0]; }\n";
    let mut all = rows;
    all.push(("hides_parameter", "return param([1, 2], 1);", 51));
    let with_local = WITH_LOCAL.map(|(_, store, _)| memory(&format!("if c > 0 {{ {store}; }}")));
    let names = WITH_LOCAL.iter().zip(&with_local);
    all.extend(names.map(|((name, _, right), body)| (*name, body.as_str(), *right)));
    all_right("region_store_right", decls, &all);
}

/// Outside of a region a branch or a loop carries the array. A block with an array of its own
/// gave that array to the outer one of the same name when a branch or a loop stored in it.
#[test]
fn a_store_outside_of_a_region_reaches_the_array_of_its_scope() {
    let own = "let mut a: [i64; 2] = [7, 8];";
    let outer = |code: &str| format!("{OUTER} {code} {READ}");
    let block = |code: &str| outer(&format!("let v: i64 = {{ {own} {code} a[0] }};"));
    let rows = [
        ("if", outer("if c > 0 { a[0] = 5; }"), 52),
        ("else", outer("if c > 1 { } else { a[0] = 5; }"), 52),
        ("for", outer("for i in 0..2 { a[i] = 5; }"), 55),
        (
            "match",
            outer("match c { 1 => { a[0] = 5; }, _ => { }, }"),
            52,
        ),
        (
            "value",
            outer("let v: i64 = if c > 0 { a[0] = 5; 3 } else { 4 };"),
            52,
        ),
        (
            "operand",
            outer("let v: i64 = 1 + (if c > 0 { a[0] = 5; 3 } else { 4 });"),
            52,
        ),
        ("hidden_if", block("if c > 0 { a[0] = 9; }"), 12),
        ("hidden_for", block("for i in 0..2 { a[i] = 9; }"), 12),
        (
            "hidden_match",
            block("match c { 1 => { a[0] = 9; }, _ => { }, }"),
            12,
        ),
        (
            "hidden_statement",
            outer(&format!("{{ {own} if c > 0 {{ a[0] = 9; }} }}")),
            12,
        ),
        (
            "hidden_operand",
            outer(&format!(
                "let v: i64 = 1 + {{ {own} if c > 0 {{ a[0] = 9; }} a[0] }};"
            )),
            12,
        ),
        (
            "hidden_in_loop",
            outer(&format!(
                "for j in 0..2 {{ let v: i64 = {{ {own} if c > 0 {{ a[0] = 9; }} a[0] }}; }}"
            )),
            12,
        ),
        (
            "hidden_value",
            outer(&format!(
                "let v: i64 = {{ {own} if c > 0 {{ a[0] = 9; }} a[0] }}; a[1] = v;"
            )),
            19,
        ),
        (
            "stored_then_hidden",
            outer(&format!(
                "let v: i64 = {{ if c > 0 {{ a[0] = 5; }} {own} if c > 0 {{ a[0] = 9; }} a[0] }};"
            )),
            52,
        ),
        (
            "hidden_memory",
            format!(
                "let c: i64 = 1; let mut a: array<i64> = [1, 2]; let v: i64 = {{ \
                 let mut a: array<i64> = [7, 8]; if c > 0 {{ a[0] = 9; }} a[0] }}; {READ}"
            ),
            12,
        ),
    ];
    let rows: Vec<_> = rows.iter().map(|(n, b, w)| (*n, b.as_str(), *w)).collect();
    all_right("store_outside_right", "", &rows);
}
