// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The function of std that a method runs also gives the types of its result and arguments, beside
//! a function of the program with the name that the method has as a call. A std module that the
//! project supplies is the one that runs, by the method and by the call.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;

use common::project_parity::{
    assert_both, assert_build, assert_refused, check, eval_passes, printed_text,
};

/// Makes the values where the program has no function with a name of std.
const MAKER: &str = "use std.vec\nuse std.map\n\
    pub fn list() -> Vec {\n    return vec_push(vec_push(vec_new(), 100000), 7)\n}\n\
    pub fn dict() -> Map {\n    return map_insert(map_insert(map_new(), 1, 100000), 2, 7)\n}\n";

/// The name of a row, the own function of the program, the statements of `score`, its result and
/// the right value of it.
type Row = (&'static str, &'static str, &'static str, &'static str, i64);

const COLLECTIONS: &[Row] = &[
    (
        "vec_len",
        "fn vec_len(v: Vec) -> i64 {\n    return 77\n}\n",
        "    let v: Vec = maker.list()\n",
        "v.len()",
        2,
    ),
    (
        "vec_get",
        "fn vec_get(v: Vec, i: i64) -> i32 {\n    return 9\n}\n",
        "    let v: Vec = maker.list()\n",
        "(v.get(0) * v.get(0)) / 100000000",
        100,
    ),
    (
        "vec_push",
        "fn vec_push(v: Vec, x: i8) -> Vec {\n    return v\n}\n",
        "    let v: Vec = maker.list()\n    let w: Vec = v.push(300)\n",
        "w.get(2) - 200",
        100,
    ),
    (
        "map_len",
        "fn map_len(m: Map) -> i64 {\n    return 77\n}\n",
        "    let m: Map = maker.dict()\n",
        "m.len()",
        2,
    ),
    (
        "map_get",
        "fn map_get(m: Map, k: i64) -> i32 {\n    return 9\n}\n",
        "    let m: Map = maker.dict()\n",
        "(m.get(1) * m.get(1)) / 100000000",
        100,
    ),
];

const STRINGS: &[Row] = &[
    (
        "get_byte_type",
        "fn string_get_byte(s: string, i: i64) -> i32 {\n    return 9\n}\n",
        "    let s: string = \"abcde\"\n",
        "(s.get_byte(1) * s.get_byte(1) * 1000000) / 100000000",
        96,
    ),
    (
        "push_str_statement",
        "fn string_push_str(s: String, b: String) -> String {\n    return \"zzzzzzzzz\"\n}\n",
        "    let mut w: String = \"ab\"\n    w.push_str(\"xy\")\n",
        "w.len()",
        4,
    ),
];

#[test]
fn a_method_of_a_vector_or_a_map_is_typed_by_std() {
    for (name, own, setup, expr, value) in COLLECTIONS {
        let main = format!(
            "use std.vec\nuse std.map\nuse maker\n{own}\
             fn score() -> i64 {{\n{setup}    return {expr}\n}}\n"
        );
        // Both run std, with a warning, and never the own function.
        let (stem, modules) = (format!("typed_{name}"), [("maker", MAKER)]);
        let (status, log) = check(&format!("{stem}_check"), &main, &modules);
        let warned = log.contains("of this file is not called");
        assert!(status == 0 && warned, "{name}: {log}");
        assert_both(&stem, &main, &modules, *value);
    }
}

#[test]
fn a_method_of_a_string_is_typed_by_std() {
    for (name, own, setup, expr, value) in STRINGS {
        let main = format!("{own}fn score() -> i64 {{\n{setup}    return {expr}\n}}\n");
        assert_both(&format!("typed_{name}"), &main, &[], *value);
    }
}

/// A `std.string` of the project whose two functions give other values than the runtime's.
fn project_string(shown: &str) -> String {
    format!(
        "{shown}fn string_trim(s: string) -> string {{\n    return \"q\"\n}}\n\
         {shown}fn string_eq(a: string, b: string) -> i64 {{\n    return 42\n}}\n"
    )
}

const TRIMMED: &str = "    let p: string = \"  ab  \"\n    let t: string = p.trim()\n    \
                       if t == \"q\" {\n        return 1\n    }\n    return 2\n";

/// Known limit: a method alone takes no name of the project's copy, so the bundled std runs, with a
/// warning, in the build and in `mindc test`. A call by the name runs the copy.
#[test]
fn a_method_runs_the_std_module_of_the_project() {
    for (name, shown) in [("pub", "pub "), ("private", "")] {
        let module = project_string(shown);
        let modules = [("std/string", module.as_str())];
        let main = format!("use std.string\nfn score() -> i64 {{\n{TRIMMED}}}\n");
        assert_both(&format!("{name}_trim"), &main, &modules, 2);
        let main = "use std.string\nfn score() -> i64 {\n    let s: string = \"abcde\"\n    \
                    return s.eq(\"zz\")\n}\n";
        assert_both(&format!("{name}_eq"), main, &modules, 0);
    }
}

#[test]
fn a_call_runs_the_std_module_of_the_project() {
    let module = project_string("pub ");
    let modules = [("std/string", module.as_str())];
    let trimmed = TRIMMED.replace("p.trim()", "string_trim(p)");
    let main = format!("use std.string\nfn score() -> i64 {{\n{trimmed}}}\n");
    assert_both("call_trim", &main, &modules, 1);
    let main = "use std.string\nfn score() -> i64 {\n    let s: string = \"abcde\"\n    \
                return string_eq(s, \"zz\")\n}\n";
    assert_both("call_eq", main, &modules, 42);
}

/// The name of a row, the declarations of the program, the body of `score` and its right value.
/// The function of the program gives another type than the function of std of its name.
type Whole = (&'static str, &'static str, &'static str, i64);

/// Two slices of the same text are equal: `score` is 1 when their texts were compared.
const SLICES: &str = "    let s: string = \"abab\"\n    \
                      if s.slice(0, 2) == s.slice(2, 4) {\n        return 1\n    }\n    return 2\n";

const OTHER_RESULT: &[Whole] = &[
    (
        "slice_i64",
        "fn string_slice(s: string, a: i64, b: i64) -> i64 {\n    return 7\n}\n",
        SLICES,
        1,
    ),
    (
        "slice_alias",
        "type Text = string\n\
         fn string_slice(s: Text, a: i64, b: i64) -> i64 {\n    return 7\n}\n",
        SLICES,
        1,
    ),
    (
        "trim_i64",
        "fn string_trim(s: string) -> i64 {\n    return 7\n}\n",
        "    let s: string = \"  ab  \"\n    let t: string = s.trim()\n    \
         if t == \"ab\" {\n        return 1\n    }\n    return 2\n",
        1,
    ),
    (
        "len_string",
        "fn string_len(s: string) -> string {\n    return \"zz\"\n}\n",
        "    let s: string = \"abcde\"\n    return s.len()\n",
        5,
    ),
    (
        "eq_bool",
        "fn string_eq(a: string, b: string) -> bool {\n    return false\n}\n",
        "    let s: string = \"abcde\"\n    return s.eq(\"abcde\") + 4\n",
        5,
    ),
    (
        "call_result",
        "fn string_slice(s: string, a: i64, b: i64) -> i64 {\n    return 7\n}\n\
         fn word() -> string {\n    return \"abab\"\n}\n",
        "    return word().slice(0, 3).len()\n",
        3,
    ),
];

/// A record of the program with the name of one of std keeps its own methods.
const OWN_RECORDS: &[Whole] = &[
    (
        "own_vec",
        "struct Vec {\n    n: i64,\n}\nfn vec_len(v: Vec) -> i64 {\n    return 77\n}\n",
        "    let v: Vec = Vec { n: 1 }\n    return v.len()\n",
        77,
    ),
    (
        "own_map",
        "struct Map {\n    n: i64,\n}\nfn map_get(m: Map, k: i64) -> i64 {\n    return 40 + k\n}\n",
        "    let m: Map = Map { n: 1 }\n    return m.get(2)\n",
        42,
    ),
    (
        "own_string",
        "struct String {\n    n: i64,\n}\nfn string_len(s: String) -> i64 {\n    return s.n + 1\n}\n",
        "    let s: String = String { n: 8 }\n    return s.len()\n",
        9,
    ),
];

#[test]
fn a_function_with_another_result_type_does_not_type_a_method_of_std() {
    for (name, own, body, value) in OTHER_RESULT {
        let main = format!("{own}fn score() -> i64 {{\n{body}}}\n");
        assert_both(&format!("other_{name}"), &main, &[], *value);
    }
}

/// Rows that the build runs and `mindc test` stops by name: it has no map or set literal.
const LITERALS: &[Whole] = &[
    (
        "map_receiver",
        "fn map_len(m: i64) -> string {\n    return \"zz\"\n}\n",
        "    let m: map<i64, i64> = {1: 10, 2: 20}\n    return m.len()\n",
        2,
    ),
    (
        "set_receiver",
        "fn map_len(m: i64) -> string {\n    return \"zz\"\n}\n",
        "    let s: set<i64> = { 7 }\n    return s.len() * 10 + s.contains(7)\n",
        11,
    ),
];

#[test]
fn a_method_of_a_map_or_set_literal_is_built() {
    for (name, own, body, value) in LITERALS {
        let main = format!("{own}fn score() -> i64 {{\n{body}}}\n");
        let stem = format!("literal_{name}");
        assert_build(&stem, &main, &[], *value);
        let (ok, log) = eval_passes(&stem, &main, &[], *value);
        let named = log.contains("literal (`{") && log.contains("does not interpret it");
        assert!(!ok && named, "{stem}: mindc test stops by name\n{log}");
    }
}

/// The receiver of the second method is not typed: the build refuses it by name. `mindc check`
/// accepts these programs and `mindc test` gives the value. `WRITTEN` has the form that builds.
const UNTYPED: &[Whole] = &[
    (
        "chain",
        "fn string_slice(s: string, a: i64, b: i64) -> i64 {\n    return 7\n}\n",
        "    let s: string = \"abcde\"\n    return s.slice(1, 3).len()\n",
        2,
    ),
    (
        "chain_generic",
        "fn string_slice<T>(s: string, a: i64, b: T) -> T {\n    return b\n}\n",
        "    let s: string = \"abcde\"\n    return s.slice(1, 3).len()\n",
        2,
    ),
    (
        "field",
        "struct P {\n    name: string,\n}\n\
         fn string_slice(s: string, a: i64, b: i64) -> i64 {\n    return 7\n}\n",
        "    let p: P = P { name: \"abab\" }\n    return p.name.slice(1, 3).len()\n",
        2,
    ),
    (
        "element",
        "fn string_slice(s: string, a: i64, b: i64) -> i64 {\n    return 7\n}\n",
        "    let a: array<string> = [\"abab\", \"cd\"]\n    return a[0].slice(0, 3).len()\n",
        3,
    ),
    (
        "parameter",
        "fn string_slice(s: string, a: i64, b: i64) -> i64 {\n    return 7\n}\n\
         fn cut(s: string) -> i64 {\n    return s.slice(0, 3).len()\n}\n",
        "    return cut(\"abab\")\n",
        3,
    ),
];

/// The same programs with the text in a local of a written type: row, the line, the new lines.
const WRITTEN: &[(&str, &str, &str)] = &[
    ("chain", "s.slice(1, 3)", "s.slice(1, 3)"),
    ("chain_generic", "s.slice(1, 3)", "s.slice(1, 3)"),
    ("field", "p.name.slice(1, 3)", "p.name.slice(1, 3)"),
    ("element", "a[0].slice(0, 3)", "e.slice(0, 3)"),
    ("parameter", "s.slice(0, 3)", "s.slice(0, 3)"),
];

#[test]
fn a_method_on_a_local_of_a_written_type_is_built() {
    for ((name, own, body, value), (row, call, typed)) in UNTYPED.iter().zip(WRITTEN) {
        assert_eq!(name, row);
        let main = format!("{own}fn score() -> i64 {{\n{body}}}\n");
        let element = if *row == "element" {
            "let e: string = a[0]\n    "
        } else {
            ""
        };
        let written = main.replace(
            &format!("return {call}.len()"),
            &format!("{element}let t: string = {typed}\n    return t.len()"),
        );
        assert_ne!(written, main, "{name}");
        assert_both(&format!("written_{name}"), &written, &[], *value);
    }
}

#[test]
fn a_method_on_an_untyped_result_is_refused_by_the_build() {
    for (name, own, body, value) in UNTYPED {
        let main = format!("{own}fn score() -> i64 {{\n{body}}}\n");
        let needles = ["[E6009]", "the type of the receiver is unknown"];
        assert_refused(&format!("untyped_{name}"), &main, &[], &needles);
        let (ok, log) = eval_passes(&format!("untyped_test_{name}"), &main, &[], *value);
        assert!(ok, "{name}:\n{log}");
    }
}

#[test]
fn a_record_of_the_program_keeps_its_methods() {
    for (name, own, body, value) in OWN_RECORDS {
        let main = format!("{own}fn score() -> i64 {{\n{body}}}\n");
        assert_both(&format!("record_{name}"), &main, &[], *value);
    }
}

#[test]
fn a_method_of_a_string_is_printed_as_what_std_gives() {
    let main = "fn string_slice(s: string, a: i64, b: i64) -> i64 {\n    return 7\n}\n\
                fn string_len(s: string) -> string {\n    return \"zz\"\n}\n\
                fn score() -> i64 {\n    let s: string = \"abab\"\n    print(s.slice(0, 2))\n    \
                print(s.len())\n    return 1\n}\n";
    let Some(out) = printed_text("printed_method", main) else {
        return;
    };
    assert!(out.starts_with("ab"), "the text of the slice: {out:?}");
    assert!(out.contains("4\n"), "the number of bytes: {out:?}");
}

#[test]
fn a_std_module_of_the_project_without_the_function_leaves_the_runtime_one() {
    let module = "pub fn string_eq(a: string, b: string) -> i64 {\n    return 42\n}\n";
    let main = "use std.string\nfn string_trim(s: string) -> i64 {\n    return 7\n}\n\
                fn score() -> i64 {\n    let p: string = \"  ab  \"\n    \
                let t: string = p.trim()\n    if t == \"ab\" {\n        return 1\n    }\n    \
                return 2\n}\n";
    assert_both("project_lacks", main, &[("std/string", module)], 1);
}

#[test]
fn a_function_of_the_program_beside_a_std_module_of_the_project() {
    let module = project_string("pub ");
    let modules = [("std/string", module.as_str())];
    let own = "fn string_trim(s: string) -> i64 {\n    return 7\n}\n";
    let main = format!("use std.string\n{own}fn score() -> i64 {{\n{TRIMMED}}}\n");
    assert_both("project_and_own", &main, &modules, 2);
}
