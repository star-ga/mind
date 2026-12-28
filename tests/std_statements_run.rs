// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `map_insert(m, k, v)`, `string_push_byte(s, b)` and the other functions of std that append to
//! their first argument, as statements.
//!
//! They give a new record back, so the statement lost its change with no message: `string_len(s)`
//! stayed 2 after `string_push_byte(s, 99)`. A build changes the record of a `Vec` in place, and
//! `mindc test` lost `vec_push(v, x)` too.
//!
//! A form has its assignment between two `~`. It runs without it and with it, in `mindc test` and
//! as an executable: `~s = ~string_push_byte(s, 99)`. All of them give the same number.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test std_statements_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "std_statements_run/of_std.rs"]
mod of_std;
use common::project_parity::{Modules, assert_both_true, assert_build, eval_passes};

const DECLS: &str = "struct Rec { s: String, m: Map, n: i64 }
struct Out { r: Rec, n: i64 }
struct C { n: i64 }
fn rec() -> Rec { return Rec { s: string_new(), m: map_new(), n: 0 } }
fn next(c: C) -> i64 { c.n = c.n + 1  return c.n - 1 }
fn pick(r: Rec) -> Rec { return r }
fn two() -> String { return \"ab\" }
fn own(s: String) -> i64 { ~s = ~string_push_byte(s, 99)\n return string_len(s) }
fn ownm(m: Map) -> i64 { ~m = ~map_insert(m, 1, 5)\n return map_len(m) }
fn change(r: Rec) { ~r.s = ~string_push_byte(r.s, 99) }
fn unit_change(r: Rec) -> unit { ~r.s = ~string_push_byte(r.s, 99) }
fn same(a: String, b: String) -> bool {
    if string_len(a) != string_len(b) { return false }
    let mut i: i64 = 0
    while i < string_len(a) { if string_get_byte(a, i) != string_get_byte(b, i) { return false }\n i = i + 1 }
    return true
}
module q { pub fn inner() -> i64 { let mut s: String = \"ab\"\n ~s = ~string_push_byte(s, 99)\n return string_len(s) } }
";

/// The name of a form, its statements and the number that they return.
type Form = (&'static str, &'static str, i64);

const BODIES: &[Form] = &[
    (
        "push_byte",
        "let mut s: String = \"ab\"\n ~s = ~string_push_byte(s, 99)\n return string_len(s) * 1000 + string_get_byte(s, 2)",
        3099,
    ),
    (
        "push_byte_empty",
        "let mut s: String = string_new()\n ~s = ~string_push_byte(s, 44)\n return string_len(s) * 1000 + string_get_byte(s, 0)",
        1044,
    ),
    (
        "push_str",
        "let mut s: String = \"ab\"\n ~s = ~string_push_str(s, \"cd\")\n return string_len(s) * 1000 + string_get_byte(s, 3)",
        4100,
    ),
    (
        "push_itself",
        "let mut s: String = \"ab\"\n ~s = ~string_push_str(s, s)\n return string_len(s)",
        4,
    ),
    (
        "push_i64",
        "let mut s: String = \"ab\"\n ~s = ~string_push_i64(s, 42)\n return string_len(s) * 1000 + string_get_byte(s, 3)",
        4050,
    ),
    (
        "map_insert",
        "let mut m: Map = map_new()\n ~m = ~map_insert(m, 1, 5)\n return map_len(m) * 100 + map_get(m, 1)",
        105,
    ),
    (
        "map_generic",
        "let mut m: Map<i64, i64> = map_new()\n ~m = ~map_insert(m, 1, 5)\n return map_len(m) * 100 + map_get(m, 1)",
        105,
    ),
    (
        "untyped",
        "let mut s = string_push_byte(\"a\", 98)\n ~s = ~string_push_byte(s, 99)\n return string_len(s)",
        3,
    ),
    (
        "handle",
        "let mut h: i64 = string_new()\n ~h = ~string_push_byte(h, 99)\n return string_len(h)",
        1,
    ),
    // `let` without `mut`, as for `vec_push`.
    (
        "no_mut",
        "let s: String = \"ab\"\n ~s = ~string_push_byte(s, 99)\n return string_len(s)",
        3,
    ),
    (
        "if",
        "let mut s: String = \"ab\"\n if string_len(s) > 1 { ~s = ~string_push_byte(s, 99) } else { s = \"x\" }\n return string_len(s)",
        3,
    ),
    (
        "value_if",
        "let mut s: String = \"ab\"\n let r: i64 = if string_len(s) > 1 { ~s = ~string_push_byte(s, 99)\n 5 } else { 6 }\n return r * 10 + string_len(s)",
        53,
    ),
    // More bytes and more pairs than the first capacity.
    (
        "while",
        "let mut s: String = string_new()\n let mut i: i64 = 0\n while i < 20 { ~s = ~string_push_byte(s, 99)\n i = i + 1 }\n return string_len(s)",
        20,
    ),
    (
        "for",
        "let mut m: Map = map_new()\n for i in 0..9 { ~m = ~map_insert(m, i, i + 6) }\n return map_len(m) * 100 + map_get(m, 1)",
        907,
    ),
    (
        "arm",
        "let mut s: String = \"ab\"\n match string_len(s) { 2 => { ~s = ~string_push_byte(s, 99) } _ => { s = \"x\" } }\n return string_len(s)",
        3,
    ),
    (
        "arm_bare",
        "let mut s: String = \"ab\"\n match string_len(s) { 2 => ~s = ~string_push_byte(s, 99), _ => { s = \"x\" } }\n return string_len(s)",
        3,
    ),
    (
        "loop_variable",
        "let g: array<String> = [\"ab\", \"x\"]\n let mut n: i64 = 0\n for t in g { ~t = ~string_push_byte(t, 9)\n n = n + string_len(t) }\n return n",
        5,
    ),
    (
        "paren",
        "let mut s: String = \"ab\"\n ~s = ~(string_push_byte((s), 99))\n return string_len(s)",
        3,
    ),
    (
        "borrow",
        "let mut s: String = \"ab\"\n ~s = ~string_push_byte(&mut s, 99)\n return string_len(s)",
        3,
    ),
    (
        "method",
        "let mut s: String = \"ab\"\n ~s = ~s.push_byte(99)\n ~s = ~s.push_str(\"cd\")\n return string_len(s)",
        5,
    ),
    ("module", "return inner()", 3),
    // A call can not give a local name another record.
    (
        "call_argument",
        "let c: C = C { n: 98 }\n let mut s: String = \"ab\"\n ~s = ~string_push_byte(s, next(c))\n return c.n * 10 + string_len(s)",
        993,
    ),
    // A block in an operand, not in an argument of a push.
    (
        "operand_block",
        "let mut s: String = \"ab\"\n let r: i64 = 10 * { ~s = ~string_push_byte(s, 99)\n 5 }\n return r + string_len(s)",
        53,
    ),
];

const PLACES: &[Form] = &[
    (
        "field",
        "let mut r = rec()\n ~r.s = ~string_push_byte(r.s, 7)\n return string_len(r.s) * 1000 + string_get_byte(r.s, 0)",
        1007,
    ),
    (
        "field_map",
        "let mut r = rec()\n ~r.m = ~map_insert(r.m, 1, 7)\n return map_len(r.m) * 100 + map_get(r.m, 1)",
        107,
    ),
    (
        "field_of_field",
        "let mut o = Out { r: rec(), n: 0 }\n ~o.r.s = ~string_push_byte(o.r.s, 7)\n return string_len(o.r.s)",
        1,
    ),
    (
        "element",
        "let mut a: array<String> = [\"ab\", \"x\"]\n ~a[0] = ~string_push_byte(a[0], 99)\n return string_len(a[0]) * 10 + string_len(a[1])",
        31,
    ),
    (
        "element_index",
        "let mut a: array<String> = [\"x\", \"ab\"]\n let i: i64 = 0\n ~a[i + 1] = ~string_push_byte(a[i + 1], 99)\n return string_len(a[1]) * 10 + string_len(a[0])",
        31,
    ),
    (
        "fixed_element",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n ~a[0] = ~string_push_byte(a[0], 99)\n return string_len(a[0])",
        3,
    ),
    (
        "fixed_branch",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n let v: i64 = if string_len(a[1]) > 0 { ~a[0] = ~string_push_byte(a[0], 99)\n 5 } else { 6 }\n return v * 10 + string_len(a[0])",
        53,
    ),
    (
        "fixed_loop",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n for i in 0..3 { match i { 1 => { ~a[0] = ~string_push_byte(a[0], 99) } _ => {} } }\n return string_len(a[0])",
        3,
    ),
    // A function of std in the argument changes no record.
    (
        "std_argument",
        "let mut r = rec()\n ~r.s = ~string_push_byte(r.s, string_len(r.s))\n ~r.s = ~string_push_byte(r.s, string_len(r.s))\n return string_len(r.s) * 1000 + string_get_byte(r.s, 1)",
        2001,
    ),
    // `-> unit` is no result: the last statement is kept.
    (
        "unit_function",
        "let r = rec()\n unit_change(r)\n return string_len(r.s)",
        1,
    ),
    (
        "parameter",
        "let mut s: String = \"ab\"\n return own(s) * 10 + ownm(map_new())",
        31,
    ),
    // The record of the caller holds the new string.
    (
        "field_of_parameter",
        "let mut r = rec()\n change(r)\n return string_len(r.s)",
        1,
    ),
];

/// Nothing to keep, or a value that the program reads: each program was right before.
const UNTOUCHED: &[Form] = &[
    (
        "no_place",
        "let mut s: String = \"ab\"\n string_push_byte(two(), 99)\n string_push_byte(\"x\", 1)\n return string_len(s)",
        2,
    ),
    (
        "slice",
        "let mut s: String = \"abc\"\n string_slice(s, 0, 1)\n string_slice_from(s, 2)\n return string_len(s)",
        3,
    ),
    (
        "capacity",
        "let mut n: i64 = 3\n string_push_capacity(n, 16)\n return n",
        3,
    ),
    // The argument gives `s` another record: the byte belongs to the old one.
    (
        "argument_assigns",
        "let mut s: String = \"ab\"\n string_push_byte(s, { s = \"zzzz\"\n 99 })\n return string_len(s)",
        4,
    ),
    (
        "constant",
        "string_push_byte(K, 99)\n return string_len(K)",
        2,
    ),
];

/// The program of a form: `score()` is 1 when it gives `want`.
fn program(decls: &str, body: &str, want: i64, assigned: bool) -> String {
    let text = format!(
        "{decls}fn form() -> i64 {{\n    {body}\n}}\nfn score() -> i64 {{\n    \
         if form() == {want} {{ return 1 }}\n    return 0\n}}\n"
    );
    let parts = text.split('~').enumerate();
    let kept = parts.filter(|(at, _)| assigned || at % 2 == 0);
    kept.map(|(_, part)| part).collect()
}

fn assert_twins(forms: &[Form]) {
    for (name, body, want) in forms {
        for assigned in [false, true] {
            let main = program(DECLS, body, *want, assigned);
            assert_both_true(&format!("std_statement_{name}_{assigned}"), &main, &[]);
        }
    }
}

fn assert_right(name: &str, decls: &str, body: &str, want: i64, modules: Modules) {
    let main = program(decls, body, want, false);
    assert_both_true(&format!("std_statement_{name}"), &main, modules);
}

#[test]
fn a_statement_keeps_its_change_in_every_body() {
    assert_twins(BODIES);
}

#[test]
fn a_statement_keeps_its_change_in_every_place() {
    assert_twins(PLACES);
}

/// The caller reads the last value of a function, so it is no statement.
#[test]
fn the_last_value_of_a_function_stays_a_value() {
    let give = "fn give() -> String { let mut s: String = \"ab\"\n string_push_byte(s, 99)\n string_push_byte(s, 100) }\n";
    assert_right("tail", give, "return string_len(give())", 4, &[]);
}

#[test]
fn a_program_without_a_lost_change_stays_as_it_is() {
    let decls = format!("const K: String = \"ab\"\n{DECLS}");
    for (name, body, want) in UNTOUCHED {
        assert_right(name, &decls, body, *want, &[]);
    }
}

/// `mindc test` runs the bodies of std, where `vec_push` gives a new record. A build pushes in
/// place, so there both forms were right.
#[test]
fn a_push_to_a_vec_is_kept_in_mindc_test_too() {
    let push = "let v: Vec = vec_new()\n for i in 0..5 { vec_push(v, i + 1) }\n return vec_len(v) * 10 + vec_get(v, 4)";
    assert_right("vec_push", "", push, 55, &[]);
    let args = "let a = args_new()\n args_push(a, \"x\")\n return args_len(a)";
    assert_right("args_push", "import std.cli\n", args, 1, &[]);
}

#[test]
fn a_call_with_its_module_keeps_its_change() {
    let string =
        "let mut s: String = \"ab\"\n string.string_push_byte(s, 99)\n return string_len(s)";
    assert_right("qualified_string", "import std.string\n", string, 3, &[]);
    let map = "let mut m: Map = map_new()\n map.map_insert(m, 1, 5)\n return map_get(m, 1)";
    assert_right("qualified_map", "import std.map\n", map, 5, &[]);
}

/// A new function of std that appends stands here by itself. In the executable, `score()` is 0 or
/// the number of the first function whose statement and assignment differ.
#[test]
fn every_function_of_std_that_appends_keeps_its_change() {
    let new_value = ["string_slice", "string_slice_from"];
    let mut found = of_std::functions_of_std();
    found.retain(|(_, name, ..)| !new_value.contains(&name.as_str()));
    // Each function of these two modules gives a new text and leaves its argument as it is.
    found.retain(|(module, ..)| !matches!(module.as_str(), "string_edit" | "string_f64_parse"));
    assert_eq!(found.len(), 29, "{found:?}");
    // `mindc test` compares no two strings of `std.tui` with `==`: length and bytes.
    let same =
        &DECLS[DECLS.find("fn same").expect("fn same")..DECLS.find("module q").expect("module q")];
    let imports = format!("import std.io\nimport std.tui\n{same}");
    let (mut decls, mut score) = (imports.clone(), String::new());
    for (at, (_, name, args, ty)) in found.iter().enumerate() {
        let (start, same) = match ty.as_str() {
            "Map" => ("map_new()", "map_len(p) == 1 && map_len(t) == 1"),
            // `mindc test` stops inside this function when its `String` comes from a literal, a
            // limit of its own: the same two bytes, made by pushes.
            _ if name == "tui_box_render" => (
                "string_push_byte(string_push_byte(string_new(), 97), 98)",
                "string_len(p) > 2 && same(p, t)",
            ),
            _ => ("\"ab\"", "string_len(p) > 2 && same(p, t)"),
        };
        let form = format!(
            "fn f{at}() -> bool {{\n    let mut p: {ty} = {start}\n    {name}(p{args})\n    \
             let t: {ty} = {name}({start}{args})\n    return {same}\n}}\n"
        );
        let one = format!("    if !f{at}() {{ return {} }}\n", at + 1);
        let main = format!("{imports}{form}fn score() -> i64 {{\n{one}    return 0\n}}\n");
        let (ok, log) = eval_passes(&format!("std_statement_of_{name}"), &main, &[], 0);
        assert!(ok, "{name}: mindc test\n{log}");
        decls += &form;
        score += &one;
    }
    let main = format!("{decls}fn score() -> i64 {{\n{score}    return 0\n}}\n");
    assert_build("std_statement_every_function", &main, &[], 0);
}
