// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An insert in a `region` and what stands beside it: the other exits of the region, the `let`s of
//! the region, and whole programs that fill a map in a region and read it after the region. A
//! statement of std that appends is kept in a region too.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_inserts_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both_true, assert_build};
use common::region_forms::assert_refused_codes;
use libmind::eval::lower_to_ir;
use libmind::ir::Instr;

/// `score()` is 1 when `form()` of `source` returns `want`.
fn assert_form(stem: &str, source: &str, want: i64) {
    let main = format!(
        "{source}fn score() -> i64 {{\n if form() == {want} {{ return 1 }}\n return 0\n}}\n"
    );
    assert_build(&format!("region_inserts_{stem}"), &main, &[], 1);
}

fn form(body: &str) -> String {
    format!("struct P {{ x: i64 }}\nfn form() -> i64 {{\n {body}\n}}\n")
}

/// The region is a statement of the function, and it has several exits.
const EXITS: &[(&str, &str, i64)] = &[
    (
        "number",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n region { m.insert(1, 7)\n r = 5 }\n return m.length * 100 + r",
        105,
    ),
    (
        "set_in_a_loop",
        "let mut seen: set<i64> = {}\n let mut k: i64 = 0\n region { for i in 0..3 { seen.add(i)\n k = k + 1 } }\n return seen.length * 100 + k",
        303,
    ),
    (
        "two_maps",
        "let mut m: map<i64, i64> = {}\n let mut n: map<i64, i64> = {}\n region { m.insert(1, 7)\n n.insert(1, 1) }\n return (m.length + n.length) * 100 + m.get(1) + n.get(1)",
        208,
    ),
    (
        "local_of_the_same_name",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n region { m.insert(1, 7)\n r = 5\n if r > 3 { let mut m: i64 = 3\n m = m + 1\n r = m } }\n return m.length * 100 + r",
        104,
    ),
];

/// A tuple that leaves a region beside an insert: the check refuses it.
const REFUSED_EXITS: &[(&str, &str)] = &[(
    "tuple_let",
    "let mut m: map<i64, i64> = {}\n let (a, b) = region { m.insert(1, 7); (1, 2) }\n return m.length * 100 + a * 10 + b",
)];

/// A `let` of a region ends with the region. No insert here.
const LETS: &[(&str, &str, i64)] = &[
    (
        "in_an_if",
        "let a: i64 = 7\n let mut x: i64 = 1\n if a > 0 { region { let mut x: i64 = a\n if a > 3 { x = 5 } } }\n return x",
        1,
    ),
    (
        "beside_one_exit",
        "let a: i64 = 7\n let mut r: i64 = 0\n let x: i64 = 1\n region { let mut x: i64 = a\n if a > 3 { x = 5\n r = x } }\n return x * 10 + r",
        15,
    ),
    (
        "in_a_loop",
        "let a: i64 = 7\n let mut x: i64 = 1\n let mut i: i64 = 0\n while i < 1 { region { let mut x: i64 = a\n if a > 3 { x = 5 } }\n i = i + 1 }\n return x",
        1,
    ),
    (
        "in_an_outer_region",
        "let a: i64 = 7\n let mut x: i64 = 1\n region { region { let mut x: i64 = a\n if a > 3 { x = 5 } } }\n return x",
        1,
    ),
    (
        "beside_the_value",
        "let a: i64 = 7\n let mut x: i64 = 1\n let v: i64 = region { let mut x: i64 = a\n if a > 3 { x = 5 }\n x }\n return x * 10 + v",
        15,
    ),
    (
        "record",
        "let p: P = P { x: 1 }\n region { let mut p: P = P { x: 9 }\n if p.x > 3 { p = P { x: 7 } } }\n return p.x",
        1,
    ),
];

#[test]
fn a_region_statement_carries_each_exit() {
    for (name, body, want) in EXITS {
        assert_form(name, &form(body), *want);
    }
    // The statement insert of this form is reported too, as E2300.
    for (name, body) in REFUSED_EXITS {
        let codes = ["E2300", "safety::region_escape"];
        assert_refused_codes(name, &form(body), &codes);
    }
}

#[test]
fn a_let_of_a_region_stays_in_it() {
    for (name, body, want) in LETS {
        assert_form(name, &form(body), *want);
    }
}

const APPEND_DECLS: &str = "struct Rec { s: String, n: i64 }
fn touch(o: Rec) { o.n = o.n + 1 }
fn early(n: i64) -> i64 {
    let mut s: String = \"ab\"
    region { string_push_byte(s, 99)\n if n > 0 { return string_len(s) } }
    return 0
}
";

/// A statement of std that appends in a region. `mindc test` and the executable give one number.
/// Before, each append was lost: `beside_an_assignment` gave 52, `two_appends` 20, `value` 72.
const APPENDS: &[(&str, &str, i64)] = &[
    (
        "beside_an_assignment",
        "let mut s: String = \"ab\"\n let mut r: i64 = 0\n region { string_push_byte(s, 99)\n r = 5 }\n return r * 10 + string_len(s)",
        53,
    ),
    (
        "two_appends",
        "let mut s: String = \"ab\"\n let mut m: Map = map_new()\n region { string_push_byte(s, 99)\n map_insert(m, 1, 5) }\n return string_len(s) * 10 + map_len(m)",
        31,
    ),
    (
        "value",
        "let mut s: String = \"ab\"\n let r: i64 = region { string_push_byte(s, 99)\n 7 }\n return r * 10 + string_len(s)",
        73,
    ),
    (
        "operand",
        "let mut s: String = \"ab\"\n let r: i64 = 2 + region { string_push_byte(s, 99)\n 5 }\n return r * 10 + string_len(s)",
        73,
    ),
    (
        "alone",
        "let mut s: String = \"ab\"\n region { string_push_byte(s, 99) }\n return string_len(s)",
        3,
    ),
    (
        "method",
        "let mut s: String = \"ab\"\n let mut r: i64 = 0\n region { s.push_byte(99)\n r = 5 }\n return r * 10 + string_len(s)",
        53,
    ),
    (
        "nested",
        "let mut s: String = \"ab\"\n let mut r: i64 = 0\n region { region { string_push_byte(s, 99) }\n r = 5 }\n return r * 10 + string_len(s)",
        53,
    ),
    (
        "end_of_a_branch",
        "let mut s: String = \"ab\"\n let mut r: i64 = 0\n if r == 0 { region { r = 5\n string_push_byte(s, 99) } }\n return r * 10 + string_len(s)",
        53,
    ),
    (
        "field",
        "let o: Rec = Rec { s: \"ab\", n: 0 }\n region { string_push_byte(o.s, 99) }\n return string_len(o.s)",
        3,
    ),
    (
        "element",
        "let mut a: array<String> = [\"ab\", \"x\"]\n region { string_push_byte(a[0], 99) }\n return string_len(a[0])",
        3,
    ),
    (
        "string_of_the_region",
        "let mut r: i64 = 0\n region { let mut t: String = \"ab\"\n string_push_byte(t, 99)\n r = string_len(t) }\n return r",
        3,
    ),
    (
        "record_of_the_region",
        "let mut r: i64 = 0\n region { let o: Rec = Rec { s: \"ab\", n: 0 }\n string_push_byte(o.s, 99)\n r = string_len(o.s) }\n return r",
        3,
    ),
    (
        "in_a_loop",
        "let mut s: String = string_new()\n let mut i: i64 = 0\n while i < 200 { region { string_push_byte(s, 99) }\n i = i + 1 }\n return string_len(s)",
        200,
    ),
    (
        "in_a_loop_beside",
        "let mut s: String = string_new()\n let mut i: i64 = 0\n while i < 200 { region { string_push_byte(s, 99)\n i = i + 1 } }\n return string_len(s)",
        200,
    ),
    (
        "break_out_of_it",
        "let mut s: String = \"ab\"\n let mut i: i64 = 0\n while i < 10 { region { string_push_byte(s, 99)\n if string_len(s) == 4 { break } }\n i = i + 1 }\n return string_len(s) * 10 + i",
        41,
    ),
    ("return_out_of_it", "return early(1)", 3),
    // The region ends a loop body with a call that nobody reads.
    (
        "ends_in_a_call",
        "let mut s: String = \"ab\"\n let o: Rec = Rec { s: \"\", n: 0 }\n let mut i: i64 = 0\n while i < 3 { i = i + 1\n region { string_push_byte(s, 99)\n touch(o) } }\n return string_len(s) * 10 + o.n",
        53,
    ),
];

#[test]
fn an_append_in_a_region_is_kept() {
    for (name, body, want) in APPENDS {
        let main = format!(
            "{APPEND_DECLS}fn form() -> i64 {{\n {body}\n}}\nfn score() -> i64 {{\n \
             if form() == {want} {{ return 1 }}\n return 0\n}}\n"
        );
        assert_both_true(&format!("region_appends_{name}"), &main, &[]);
    }
}

#[test]
fn an_append_and_an_insert_in_one_region_are_kept() {
    let body = "let mut s: String = \"ab\"\n let mut m: map<i64, i64> = {}\n \
                region { string_push_byte(s, 99)\n m.insert(1, 5) }\n \
                return string_len(s) * 10 + m.length";
    assert_form("append_and_insert", &form(body), 31);
}

/// Does a region of `code` carry its exits out? Its exit then has the smaller id.
fn marked(code: &[Instr]) -> bool {
    code.iter().any(|instr| match instr {
        Instr::Region {
            body,
            enter_id,
            exit_id,
            ..
        } => exit_id < enter_id || marked(body),
        Instr::FnDef { body, .. } | Instr::While { body, .. } => marked(body),
        Instr::If {
            then_instrs,
            else_instrs,
            ..
        } => marked(then_instrs) || marked(else_instrs),
        _ => false,
    })
}

#[test]
fn only_a_region_with_an_insert_is_lowered_in_another_way() {
    let lowered = |body: &str| {
        let module = libmind::parser::parse(&form(body)).expect("a program that parses");
        lower_to_ir(&module).expect("lower").instrs
    };
    for (name, body, _) in LETS {
        assert!(!marked(&lowered(body)), "{name}");
    }
    for (name, body, _) in EXITS {
        assert!(marked(&lowered(body)), "{name}");
    }
}

/// Whole programs: each fills a map in a region and reads it after 100 rounds of new values.
const PROGRAMS: &[(&str, &str, i64)] = &[
    (
        "insert_record",
        include_str!("region_inserts_run/insert_record.mind"),
        307,
    ),
    (
        "insert_string",
        include_str!("region_inserts_run/insert_string.mind"),
        26566,
    ),
    (
        "insert_array",
        include_str!("region_inserts_run/insert_array.mind"),
        20307,
    ),
    (
        "insert_map",
        include_str!("region_inserts_run/insert_map.mind"),
        20307,
    ),
    (
        "assign_map",
        include_str!("region_inserts_run/assign_map.mind"),
        20307,
    ),
    (
        "field_map",
        include_str!("region_inserts_run/field_map.mind"),
        20307,
    ),
    (
        "push_map",
        include_str!("region_inserts_run/push_map.mind"),
        20307,
    ),
    (
        "call_map",
        include_str!("region_inserts_run/call_map.mind"),
        20307,
    ),
    (
        "retif_map",
        include_str!("region_inserts_run/retif_map.mind"),
        20307,
    ),
    (
        "capassign_map",
        include_str!("region_inserts_run/capassign_map.mind"),
        20307,
    ),
    (
        "two4_map",
        include_str!("region_inserts_run/two4_map.mind"),
        307,
    ),
    (
        "inside_map_i64",
        include_str!("region_inserts_run/inside_map_i64.mind"),
        220,
    ),
];

#[test]
fn a_map_that_a_region_filled_keeps_its_entries() {
    for (name, source, want) in PROGRAMS {
        // The harness writes its own `main`, around a `score` that compares.
        let (code, _) = source.split_once("fn main()").expect("a main");
        let code = code.replace("fn score()", "fn form()");
        assert_form(name, &code, *want);
    }
}
