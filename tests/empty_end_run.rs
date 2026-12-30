// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function with a result type that comes to its end without a value gives the empty value of
//! that type, in the executable and in `mindc test`.
//!
//! Each row has two ways: `t(3)` reaches the open end and `t(9)` takes the `return`. The score of
//! the open way is 40, which no 0, no wrong text and no wrong record gives. A type without an empty
//! value stops the program there. A `return;` gives the same value, whatever stands before it.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test empty_end_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_stopped, check};

struct Row {
    name: &'static str,
    /// The declarations: in the file, or in the module `m`.
    decls: &'static str,
    ty: &'static str,
    /// The value of the `return`.
    value: &'static str,
    /// The number that `r` gives: 0 for an empty value.
    score: &'static str,
    /// The result of the program on the way that takes the `return`.
    taken: i64,
}

const fn row(
    name: &'static str,
    decls: &'static str,
    ty: &'static str,
    value: &'static str,
    score: &'static str,
    taken: i64,
) -> Row {
    Row {
        name,
        decls,
        ty,
        value,
        score,
        taken,
    }
}

const TEXT: &str = "import std.string;";
const PAIR: &str = "struct Q { x: i64, y: i64 }";
const INNER: &str = "struct I { a: i64 }\nstruct Q { x: i64, i: I }";
const WITH_TEXT: &str = "import std.string;\nstruct Q { x: i64, s: String }";
const OF_C: &str = "match r { C::A => 0, C::B(v) => v }";
const OF_OPTION: &str = "match r { Some(v) => v, None => 0 }";
const NESTED: &str = "Q { x: 7, i: I { a: 2 } }";

const ROWS: &[Row] = &[
    row("text", TEXT, "String", "\"abc\"", "string_len(r)", 43),
    row("float", "", "f64", "2.0", "r as i64", 42),
    row(
        "vec",
        "import std.vec;",
        "Vec",
        "vec_push(vec_new(), 5)",
        "vec_len(r)",
        41,
    ),
    row(
        "map",
        "import std.map;",
        "Map",
        "map_insert(map_new(), 1, 2)",
        "map_len(r)",
        41,
    ),
    row("tuple", "", "(i64, i64)", "(4, 5)", "r.0 + r.1", 49),
    row("record", PAIR, "Q", "Q { x: 7, y: 8 }", "r.x + r.y", 55),
    row("record_of_records", INNER, "Q", NESTED, "r.x + r.i.a", 49),
    row(
        "record_of_text",
        WITH_TEXT,
        "Q",
        "Q { x: 7, s: \"abc\" }",
        "r.x + string_len(r.s)",
        50,
    ),
    row(
        "alias",
        "struct Q { x: i64 }\ntype A = Q;",
        "A",
        "Q { x: 7 }",
        "r.x",
        47,
    ),
    row("option", "", "Option<i64>", "Some(7)", OF_OPTION, 47),
    row("enum", "enum C { A, B(i64) }", "C", "C::B(5)", OF_C, 45),
];

/// The same types, declared in another file of the program.
const FAR: &[Row] = &[
    row(
        "far_record",
        "pub struct Q { x: i64, y: i64 }",
        "Q",
        "Q { x: 7, y: 8 }",
        "r.x + r.y",
        55,
    ),
    row(
        "far_enum",
        "pub enum C { A, B(i64) }",
        "C",
        "C::B(5)",
        OF_C,
        45,
    ),
];

/// Types without an empty value: the declarations, with `t` and `score`, and the value of `t(9)`.
const NONE: &[(&str, &str, i64)] = &[
    (
        "result",
        "fn t(n: i64) -> Result<i64, i64> { if n > 5 { return Ok(7); } }\n\
         fn score() -> i64 { return match t(WAY) { Ok(v) => v, Err(e) => e }; }",
        7,
    ),
    (
        "enum_first",
        "enum C { B(i64), A }\nfn t(n: i64) -> C { if n > 5 { return C::B(5); } }\n\
         fn score() -> i64 { return match t(WAY) { C::A => 0, C::B(v) => v }; }",
        5,
    ),
    (
        "reference",
        "struct Q { x: i64 }\nfn t(q: &Q, n: i64) -> &Q { if n > 5 { return q; } }\n\
         fn score() -> i64 { let q: Q = Q { x: 6 }; let r: &Q = t(&q, WAY); return r.x; }",
        6,
    ),
];

/// Numbers: their empty value is 0, and the lowering writes it.
const NUMBERS: &[Row] = &[
    row("whole", "", "i64", "7", "r", 47),
    row("narrow", "", "u8", "7", "r as i64", 47),
    row("truth", "", "bool", "true", "if r { 7 } else { 0 }", 47),
];

/// Before the `return;` stands a number, a value of the type itself, or it is not the last line.
const RETURNS: [&str; 3] = [
    "if n > 5 { return VALUE; } n + 3; return;",
    "if n > 5 { return VALUE; } let v: TYPE = VALUE; v; return;",
    "if n < 5 { n + 3; return; } return VALUE;",
];

/// One function for each of [`RETURNS`], and the sum of their scores.
fn returning(row: &Row, n: i64) -> String {
    let Row {
        ty, value, score, ..
    } = row;
    let mut text = format!("{}\n", row.decls);
    for (i, body) in RETURNS.iter().enumerate() {
        let body = body.replace("VALUE", value).replace("TYPE", ty);
        text += &format!(
            "fn t{i}(n: i64) -> {ty} {{ {body} }}\n\
             fn s{i}() -> i64 {{ let r: {ty} = t{i}({n}); return {score}; }}\n"
        );
    }
    text + "fn score() -> i64 { return s0() + s1() + s2() + 40; }\n"
}

fn program(row: &Row, head: &str, n: i64) -> String {
    let Row {
        ty, value, score, ..
    } = row;
    format!(
        "{head}\nfn t(n: i64) -> {ty} {{ if n > 5 {{ return {value}; }} }}\n\
         fn score() -> i64 {{ let r: {ty} = t({n}); let s: i64 = {score}; return s + 40; }}\n"
    )
}

fn both_ways(row: &Row, head: &str, modules: Modules) {
    for (way, n, expected) in [("open", 3, 40), ("taken", 9, row.taken)] {
        let stem = format!("empty_end_{}_{way}", row.name);
        assert_both(&stem, &program(row, head, n), modules, expected);
    }
}

#[test]
fn an_open_end_gives_the_empty_value_of_its_type() {
    for row in ROWS {
        both_ways(row, row.decls, &[]);
    }
}

#[test]
fn a_return_without_a_value_gives_the_empty_value_of_its_type() {
    for row in NUMBERS.iter().chain(ROWS) {
        let taken = (row.taken - 40) * 3 + 40;
        for (way, n, expected) in [("open", 3, 40), ("taken", 9, taken)] {
            let stem = format!("empty_return_{}_{way}", row.name);
            assert_both(&stem, &returning(row, n), &[], expected);
        }
    }
}

#[test]
fn a_type_of_another_file_has_its_empty_value() {
    for row in FAR {
        both_ways(row, "import m;", &[("m", row.decls)]);
    }
    let head = "import m;\nstruct Q { x: i64, i: I }";
    let part = row("far_part", "", "Q", NESTED, "r.x + r.i.a", 49);
    both_ways(&part, head, &[("m", "pub struct I { a: i64 }")]);
}

#[test]
fn a_type_without_an_empty_value_stops_at_an_open_end() {
    for (name, text, value) in NONE {
        let stem = format!("empty_end_{name}");
        let taken = text.replace("WAY", "9");
        assert_both(&format!("{stem}_taken"), &taken, &[], *value);
        let (status, said) = check(&stem, &taken, &[]);
        assert!(status == 0 && said.contains("no_value"), "{stem}: {said}");
        let line = "the function `t` came to its end without a value";
        assert_stopped(&stem, &text.replace("WAY", "3"), &[], line);
    }
}

/// Each program prints what it printed before an end without a value had a rule, and one that
/// comes to such an end stops there.
#[test]
fn the_ways_of_a_type_without_an_empty_value() {
    let programs = include_str!("fixtures/program_rows/stopped_ends.txt");
    common::name_rows::table("stopped_ends", programs);
}

/// The value of a function that changes a collection: dropped by each call, or read by one.
#[test]
fn a_function_called_for_its_change_goes_on() {
    let programs = include_str!("fixtures/program_rows/dropped_ends.txt");
    common::name_rows::table("dropped_ends", programs);
}
