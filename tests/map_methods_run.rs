// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The methods of a map and a set: what each one gives, and which arguments it takes.
//!
//! A map keeps each key and value in a word of 64 bits. A float goes in as its bits, so each read
//! gives the type that the map declares, whatever expression the map is. A key, a value or a set
//! of another type is refused.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test map_methods_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, assert_refused};

const HEAD: &str = "import std.map;\nimport std.string;\nstruct P { x: i64 }\nstruct Q { a: f64, x: i64 }\n\
    struct Bag { m: map<i64, f64>, ms: array<map<i64, f64>>, s: set<String> }\n\
    fn mk() -> map<i64, f64> { let mut m: map<i64, f64> = map_new(); m.insert(1, 2.5); return m; }\n\
    fn of(m: &map<i64, f64>) -> f64 { return m.get(1); }\n\
    fn ints(m: map<i64, i64>) -> i64 { return m.get(1); }\n\
    fn words(m: Map) -> i64 { return map_get(m, 1); }\n";

fn program(body: &str) -> String {
    format!("{HEAD}fn score() -> i64 {{\n{body}\n}}\n")
}

fn holds(rows: &[(&str, &str)]) {
    for (name, body) in rows {
        assert_build(&format!("map_methods_{name}"), &program(body), &[], 1);
    }
}

#[test]
fn a_read_of_a_map_with_float_values_gives_the_float() {
    holds(&[
        ("call", "if mk().get(1) == 2.5 { return 1; }\n return 0;"),
        (
            "beside_a_whole_number",
            "if mk().get(1) > 100 { return 0; }\n return 1;",
        ),
        (
            "cast",
            "if mk().get(1) as i64 == 2 { return 1; }\n return 0;",
        ),
        (
            "borrow",
            "let m = mk();\n if of(&m) == 2.5 { return 1; }\n return 0;",
        ),
        (
            "field_and_element",
            "let mut b: Bag = Bag { m: {1: 4}, ms: [mk()], s: {} };\n b.m.insert(2, 0.5);\n \
             if b.ms[0].get(1) + b.m.get(1) + b.m.get(2) == 7.0 { return 1; }\n return 0;",
        ),
        (
            "default_and_missing",
            "let m: map<String, f64> = {\"a\": 1.5};\n \
             if m.get_or(\"a\", 9.0) + m.get_or(\"b\", 0.25) + m.get(\"c\") == 1.75 { return 1; }\n \
             return 0;",
        ),
        (
            "loop_and_replace",
            "let mut m: map<i64, f64> = {1: 1.5, 2: 2.0};\n m.insert(2, 3.25);\n m.remove(1);\n \
             m.insert(7, -0.25);\n let mut t: f64 = 0.0;\n for k in m { t = t + m.get(k); }\n \
             if t == 3.0 { return 1; }\n return 0;",
        ),
        (
            "single",
            "let mut m: map<i64, f32> = {};\n m.insert(1, 0.1);\n let a: f32 = m.get(1);\n \
             let b: f32 = 0.1;\n if a == b { return 1; }\n return 0;",
        ),
    ]);
}

#[test]
fn each_method_gives_its_type() {
    holds(&[
        (
            "texts",
            "let mut m: map<String, String> = {\"k\": \"hi\"};\n \
             let a: String = m.get_or(\"k\", \"none\");\n let b: String = m.get_or(\"q\", \"none\");\n \
             let v: array<String> = m.values();\n \
             if string_len(a) * 100 + string_len(b) * 10 + string_len(v[0]) == 242 { return 1; }\n \
             return 0;",
        ),
        (
            "nested",
            "let mut m: map<String, map<i64, i64>> = {};\n m.insert(\"k\", {1: 5});\n \
             if m.get(\"k\").get(1) * 100 + m.get(\"k\").keys()[0] * 10 + m.get(\"k\").len() == 511 \
             { return 1; }\n return 0;",
        ),
        (
            "records",
            "let mut m: map<i64, P> = {};\n m.insert(1, P { x: 1 });\n let mut p: P = m.get(1);\n \
             p.x = 7;\n let mut s: i64 = 0;\n for v in m.values() { s += v.x; }\n \
             if s == 7 { return 1; }\n return 0;",
        ),
        (
            "sets",
            "let a: set<i64> = {1, 2, 3};\n let b: set<i64> = {9, 3, 2};\n let mut s: i64 = 0;\n \
             for x in a.union(b) { s = s * 10 + x; }\n for x in a.intersection(b) { s = s * 10 + x; }\n \
             for x in a.difference(b) { s = s * 10 + x; }\n \
             if s == 1239231 && a.len() + b.len() == 6 { return 1; }\n return 0;",
        ),
        (
            "sets_of_texts",
            "let a: set<String> = {\"a\", \"b\"};\n let mut b: set<String> = {};\n \
             b.add(string_slice(\"xbx\", 1, 2));\n b.add(\"c\");\n \
             let u: set<String> = a.union(b);\n \
             if u.len() * 100 + a.intersection(b).len() * 10 + a.difference(b).len() == 311 \
             { return 1; }\n return 0;",
        ),
        (
            "bool_keys_and_u64_values",
            "let mut m: map<bool, u64> = {};\n m.insert(true, 18446744073709551615);\n \
             if m.get(true) > 5 && m.get_or(false, 3) == 3 { return 1; }\n return 0;",
        ),
    ]);
}

/// A program that has a function with the name of a new method keeps it.
#[test]
fn a_function_of_the_program_is_still_the_method() {
    let main = "fn map_remove(m: map<i64, i64>, k: i64) -> i64 { return m.get(k) * 10; }\n\
        fn set_union(a: set<i64>, b: set<i64>) -> i64 { return a.len() * 100 + b.len(); }\n\
        fn score() -> i64 {\n    let m: map<i64, i64> = {1: 1, 2: 2};\n    \
        let a: set<i64> = {1, 2};\n    let b: set<i64> = {3, 4, 5};\n    \
        if m.remove(2) == 20 && m.len() == 2 && a.union(b) == 203 { return 1; }\n    return 0;\n}\n";
    assert_build("map_methods_own", main, &[], 1);
}

#[test]
fn another_type_is_refused() {
    let text = "let m: map<String, i64> = {\"a\": 1};\n";
    let ints = "let m: map<i64, i64> = {1: 5};\n";
    let set = "let a: set<i64> = {1, 2};\n";
    let rows = [
        (
            "float_into_i64",
            "",
            "let x: i64 = mk().get(1);\n return x;",
            "E2001",
        ),
        (
            "i64_into_float",
            ints,
            "let x: f64 = m.get(1);\n return x as i64;",
            "E2001",
        ),
        (
            "parameter_of_whole_numbers",
            "",
            "return ints(mk());",
            "E2001",
        ),
        (
            "parameter_of_the_record",
            "",
            "return words(mk());",
            "E2001",
        ),
        ("name_of_std", "", "return map_get(mk(), 1);", "E2001"),
        (
            "list_of_floats",
            "",
            "return mk().values().len();",
            "for k in m",
        ),
        (
            "float_key",
            "let mut m: map<f64, i64> = {};\n",
            "m.insert(1.5, 1);\n return 0;",
            "E2001",
        ),
        (
            "remove_number",
            text,
            "m.remove(5);\n return 0;",
            "takes a key of type",
        ),
        (
            "get_number",
            text,
            "return m.get(5);",
            "takes a key of type",
        ),
        (
            "get_length",
            text,
            "let xs: array<i64> = [1];\n return m.get(xs.len());",
            "takes a key of type",
        ),
        (
            "get_calculation",
            text,
            "return m.get(2 * 3 + 1);",
            "takes a key of type",
        ),
        (
            "record_with_another_count_of_fields",
            "let bs: array<Q> = [Q { a: 1.5, x: 9 }];\n let mut w: map<i64, P> = {};\n",
            "w.insert(1, bs[0]);\n return w.get(1).x;",
            "E2001",
        ),
        (
            "get_or_number",
            text,
            "return m.get_or(5, 9);",
            "takes a key of type",
        ),
        (
            "get_or_text",
            text,
            "return m.get_or(\"a\", \"text\");",
            "E2001",
        ),
        ("remove_text", ints, "m.remove(\"a\");\n return 0;", "E2001"),
        (
            "contains_text",
            ints,
            "return m.contains_key(\"a\");",
            "E2001",
        ),
        (
            "one_argument_of_two",
            ints,
            "return m.get_or(1);",
            "takes 2 argument(s)",
        ),
        ("union_of_maps", ints, "return m.union(m).len();", "E"),
        (
            "union_with_a_number",
            set,
            "return a.union(5).len();",
            "E2001",
        ),
        (
            "union_with_a_list",
            set,
            "let xs: array<i64> = [1];\n return a.union(xs).len();",
            "E2001",
        ),
        (
            "union_of_two_types",
            set,
            "let b: set<String> = {\"a\", \"b\"};\n return a.union(b).len();",
            "takes a set of type",
        ),
    ];
    for (name, head, body, needle) in rows {
        assert_refused(
            &format!("map_refused_{name}"),
            &program(&format!("{head} {body}")),
            &[],
            &[needle],
        );
    }
}
