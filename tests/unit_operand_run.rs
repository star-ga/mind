// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A form that gives nothing, where an operator, `print`, an index, a `match` or a container
//! works with its value.
//!
//! The build made such a program, and the value was 0 or the last number. Each place is refused
//! at the call with E2001, as an argument is, and beside it stands the program with a number.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test unit_operand_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused};

const METHOD: &str = "trait Say {\n    fn say(self) -> unit\n}\nstruct Q { n: i64 }\n\
    impl Say for Q {\n    fn say(self) -> unit { print(self.n); }\n}\n";
const DECLS: &str = "fn none() { print(1); }\n\
    fn unit_fn() -> unit { print(1); }\n\
    fn four() -> i64 { return 4; }\n\
    fn first(u: (), x: i64) -> i64 { return x; }\n";

/// Each place with `{v}` in it. With `four()` there, `score()` is 4.
const PLACES: [(&str, &str); 10] = [
    ("compound", "let mut a: i64 = 0; a += {v}; return a;"),
    (
        "insert",
        "let mut m: map<i64, i64> = {}; m.insert(1, {v}); return m.get(1);",
    ),
    (
        "push",
        "let mut xs: array<i64> = []; xs.push({v}); return xs[0];",
    ),
    ("let_used", "let a = {v}; return a + 0;"),
    ("print", "print({v}); return 4;"),
    (
        "index",
        "let xs: [i64; 5] = [0, 1, 2, 3, 4]; return xs[{v}];",
    ),
    ("plus", "return 0 + {v};"),
    ("compare", "if {v} == 4 { return 4; } return 0;"),
    ("scrutinee", "return match {v} { 4 => 4, _ => 0, };"),
    (
        "element",
        "let mut xs: [i64; 1] = [0]; xs[0] = {v}; return xs[0];",
    ),
];

fn score(body: &str) -> String {
    format!(
        "{METHOD}{DECLS}fn score() -> i64 {{ let q: Q = Q {{ n: 4 }}; let qs: [Q; 1] = [Q {{ n: 4 }}]; \
         {body} }}\n"
    )
}

/// The same without the method: `mindc test` interprets no file with a `trait` or an `impl`.
fn plain(body: &str) -> String {
    format!("{DECLS}fn score() -> i64 {{ {body} }}\n")
}

#[test]
fn a_call_that_gives_nothing_is_no_operand() {
    let kinds = [
        ("call", "none()"),
        ("unit_call", "unit_fn()"),
        ("method", "q.say()"),
        ("element_method", "qs[0].say()"),
    ];
    for (place, body) in PLACES {
        for (kind, value) in kinds {
            let main = score(&body.replace("{v}", value));
            let stem = format!("operand_{place}_{kind}");
            assert_refused(&stem, &main, &[], &["E2001", "has no value"]);
        }
    }
}

#[test]
fn the_empty_value_is_no_operand() {
    for (place, body) in PLACES {
        if ["compound", "insert", "let_used", "plus", "scrutinee"].contains(&place) {
            let main = score(&body.replace("{v}", "()"));
            let stem = format!("operand_{place}_empty");
            assert_refused(&stem, &main, &[], &["E2001", "has no value"]);
        }
    }
}

#[test]
fn the_same_places_take_a_number() {
    for (place, body) in PLACES {
        let main = plain(&body.replace("{v}", "four()"));
        let stem = format!("operand_{place}_number");
        // `mindc test` interprets no map literal either: the build alone.
        if place == "insert" {
            assert_build(&stem, &main, &[], 4);
        } else {
            assert_both(&stem, &main, &[], 4);
        }
    }
}

/// The unit value where nothing works with a number stays: a unit parameter and binding, a
/// statement, a `match` that only binds it, and a container of units.
#[test]
fn the_unit_value_stays_where_no_number_is_needed() {
    let body = "let u = none(); let w: () = u; none(); \
        let mut s: i64 = first(u, 1) + first((), 2) + first(w, 3); \
        s = s + match none() { x => first(x, 4), }; \
        match unit_fn() { _ => none(), } \
        let mut xs: array<()> = []; xs.push(()); ";
    let map = "let mut m: map<i64, ()> = {}; m.insert(1, ()); ";
    let both = plain(&format!("{body}return s;"));
    assert_both("operand_unit_stays", &both, &[], 10);
    let built = plain(&format!("{body}{map}return s;"));
    assert_build("operand_unit_in_a_map", &built, &[], 10);
}

/// A name that got a number in a branch is an operand as before.
#[test]
fn a_name_set_in_a_branch_stays_an_operand() {
    let body = "let mut a = none(); let k: i64 = four(); if k > 0 { a = 5; } return a + k;";
    assert_both("operand_set_in_branch", &plain(body), &[], 9);
}
