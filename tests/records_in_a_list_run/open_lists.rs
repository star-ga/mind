// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A list or a map whose type says no element, `vec_new()`, `[]`, `Vec`, at a place of a list of
//! records. Release 0.10.8 refused each read here, whatever record the program stores, and each build
//! still does.

use super::assert_right;
use super::common::project_parity::{assert_refused, assert_unread_element, assert_unread_own};
use super::far::FAR;

const HEAD: &str = "import std.vec;\nimport std.map;\nimport far;\nstruct P { x: i64, y: i64 }\n\
    struct All { v: array<P> }\nfn two() -> i64 { return 2; }\n";
const OWN: &str = "P { x: 10, y: 20 }";

/// Functions that a program gets when it calls them; `REC` and `LIT` are the record and its value.
/// The first two read a field of an element that has no name.
const CALLED: &[(&str, &str)] = &[
    ("take(", "fn take(v: array<P>) -> i64 { return v[0].x; }\n"),
    (
        "look(",
        "fn look(m: map<i64, P>) -> i64 { return m.get(1).x; }\n",
    ),
    ("list()", "fn list() -> array<REC> { return [LIT]; }\n"),
    (
        "maps()",
        "fn maps() -> map<i64, REC> { let mut m: map<i64, REC> = {}; m.insert(1, LIT); return m; }\n",
    ),
    (
        "bare()",
        "fn bare() -> Vec { return vec_push(vec_new(), LIT); }\n",
    ),
    (
        "fill(",
        "fn fill(v: Vec) -> i64 { v.push(LIT); return 0; }\n",
    ),
];

/// The program whose `score` is `body`, with the record `ty` that `value` makes.
fn program(body: &str, (ty, value): (&str, &str)) -> String {
    let called = CALLED.iter().filter(|(call, _)| body.contains(call));
    let called: String = called.map(|(_, text)| *text).collect();
    let text = format!("{HEAD}{called}fn score() -> i64 {{ {body} }}\n");
    text.replace("REC", ty).replace("LIT", value)
}

/// `mindc test` runs no map, and no store in a list of std.
fn tested(body: &str) -> Option<i64> {
    let not_run = ["map", "look(", "vec_new"];
    (!not_run.iter().any(|part| body.contains(part))).then_some(10)
}

/// The record of the place gets no word, the other one gets a warning, and no build reads either.
const STORED: &[(&str, &str)] = &[
    (
        "call",
        "let mut w = vec_new(); w = vec_push(w, LIT); return take(w);",
    ),
    ("direct", "return take(vec_push(vec_new(), LIT));"),
    (
        "method",
        "let mut w = vec_new(); w.push(LIT); return take(w);",
    ),
    (
        "typed",
        "let mut w = vec_new(); w.push(LIT); let v: array<P> = w; return v[0].x;",
    ),
    (
        "loop",
        "let mut w = vec_new(); for i in 0..2 { w = vec_push(w, LIT); } return take(w);",
    ),
    (
        "name",
        "let q = LIT; let mut w = vec_new(); w.push(q); return take(w);",
    ),
    (
        "map",
        "let mut m = map_new(); m = map_insert(m, 1, LIT); return look(m);",
    ),
];

/// `[]` on one path and a list of records on the other one. A place with a type is asked on each
/// path. A name holds one of the two, and no line tells which.
const EMPTY: &[(&str, &str)] = &[
    (
        "argument",
        "return take(if two() == 1 { [] } else { list() });",
    ),
    (
        "field",
        "let a = All { v: if two() == 1 { [] } else { list() } }; return a.v[0].x;",
    ),
    (
        "let",
        "let w: array<P> = if two() == 1 { [] } else { list() }; return w[0].x;",
    ),
];

/// The head builds with each function that a row calls and that reads no element, so a refusal comes
/// from the read of its row.
#[test]
fn the_heads_of_these_programs_build() {
    for (record, value) in [("P", OWN), ("far.Q", "far.q()")] {
        for (call, _) in &CALLED[2..] {
            let body = format!("return 10; // {call}\n");
            let stem = format!("head_{}_{record}", call.trim_end_matches(['(', ')']));
            assert_right(&stem, &program(&body, (record, value)), FAR, 10, false);
        }
    }
}

#[test]
fn a_new_list_is_read_by_no_new_line() {
    for (name, body) in STORED {
        let (stem, right) = (format!("stored_{name}"), program(body, ("P", OWN)));
        assert_unread_own(&stem, &right, FAR, tested(body));
        let other = program(body, ("far.Q", "far.q()"));
        assert_unread_element(&format!("{stem}_other"), &other, FAR, tested(body));
    }
}

#[test]
fn an_empty_list_on_one_path_hides_no_record() {
    for (name, body) in EMPTY {
        let (stem, right) = (format!("empty_{name}"), program(body, ("P", OWN)));
        assert_unread_own(&stem, &right, FAR, tested(body));
        let other = program(body, ("far.Q", "far.q()"));
        assert_unread_element(&format!("{stem}_other"), &other, FAR, tested(body));
    }
}

/// Nobody can tell which record a list of the type `Vec` holds, so no build reads a field of it,
/// whatever record it is.
#[test]
fn a_list_whose_type_says_no_element_is_read_by_no_new_line() {
    for (name, body) in [
        ("result", "return take(bare());"),
        ("name", "let w = bare(); return take(w);"),
        (
            "typed",
            "let w: Vec = vec_push(vec_new(), LIT); return take(w);",
        ),
        (
            "later",
            "let mut w = vec_new(); w = bare(); return take(w);",
        ),
        (
            "path",
            "let w = if two() == 1 { vec_new() } else { bare() }; return take(w);",
        ),
        (
            "if",
            "let w = if two() == 1 { [] } else { list() }; return take(w);",
        ),
        (
            "else",
            "let w = if two() == 2 { list() } else { [] }; return take(w);",
        ),
        (
            "match",
            "let w = match two() { 1 => [], _ => list() }; return take(w);",
        ),
        ("nested", "let all = [[], list()]; return take(all[1]);"),
        (
            "map",
            "let m = if two() == 1 { {} } else { maps() }; return look(m);",
        ),
        (
            "empty_map",
            "let mut m = {}; m.insert(1, LIT); return look(m);",
        ),
        (
            "filled",
            "let v: array<P> = []; let n = fill(v); return v[0].x;",
        ),
    ] {
        for record in [("P", OWN), ("far.Q", "far.q()")] {
            let stem = format!("untyped_{name}_{}", record.0);
            assert_refused(&stem, &program(body, record), FAR, &["E6009"]);
        }
    }
    let numbers =
        "let mut w: Vec = vec_new(); w = vec_push(w, 10); let v: Vec<i64> = w; return v[0];";
    assert_right(
        "untyped_number",
        &program(numbers, ("P", OWN)),
        FAR,
        10,
        false,
    );
}
