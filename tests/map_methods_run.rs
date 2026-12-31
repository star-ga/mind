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
#[path = "map_methods_run/new_map.rs"]
mod new_map;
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
             p.x = 7;\n let mut s: i64 = 0;\n for k in m.keys() { let v: P = m.get(k); s += v.x; }\n \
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

/// The map of each row is a field, so nothing beside `get` says what a value is.
const FIELDS: &str = "struct P { x: i64, y: i64 }\n\
    struct H { l: map<i64, array<i64>>, p: map<i64, array<P>>, s: map<i64, array<string>>, \
    m: map<i64, map<i64, i64>>, t: map<i64, string>, o: map<string, array<i64>> }\n\
    fn mk() -> H {\n\
    let l0: array<i64> = [4, 20]; let mut l: map<i64, array<i64>> = map_new(); l.insert(1, l0);\n\
    let p0: array<P> = [P { x: 20, y: 7 }]; let mut p: map<i64, array<P>> = map_new(); p.insert(1, p0);\n\
    let s0: array<string> = [\"ab\", \"cde\"]; let mut s: map<i64, array<string>> = map_new(); s.insert(1, s0);\n\
    let m0: map<i64, i64> = {5: 20}; let mut m: map<i64, map<i64, i64>> = map_new(); m.insert(1, m0);\n\
    let mut t: map<i64, string> = map_new(); t.insert(1, \"abc\");\n\
    let o0: array<i64> = [20]; let mut o: map<string, array<i64>> = map_new(); o.insert(\"k\", o0);\n\
    return H { l: l, p: p, s: s, m: m, t: t, o: o };\n}\n";

/// Release 0.10.8 built each of these with this value. The type of a map stands beside its name and
/// beside the whole call, and a `let` of that call had no type for a time.
#[test]
fn a_name_for_a_collection_out_of_a_map_field_keeps_its_type() {
    let rows = [
        ("list_index", "let v = h.l.get(1); return v[1];", 20),
        ("list_length", "let v = h.l.get(1); return v.length;", 2),
        ("list_len", "let v = h.l.get(1); return v.len();", 2),
        ("list_get", "let v = h.l.get(1); return v.get(1);", 20),
        (
            "list_push",
            "let mut v = h.l.get(1); v.push(9); return v[2] + v.length;",
            12,
        ),
        ("list_pop", "let mut v = h.l.get(1); return v.pop();", 20),
        (
            "list_each",
            "let v = h.l.get(1); let mut n = 0; for e in v { n = n + e; } return n;",
            24,
        ),
        ("record_length", "let v = h.p.get(1); return v.length;", 1),
        (
            "record_let",
            "let v = h.p.get(1); let e: P = v[0]; return e.x;",
            20,
        ),
        (
            "text_index",
            "let v = h.s.get(1); let e: string = v[1]; return e.len();",
            3,
        ),
        ("text_length", "let v = h.s.get(1); return v.length;", 2),
        ("map_length", "let v = h.m.get(1); return v.length;", 1),
        ("map_get", "let v = h.m.get(1); return v.get(5);", 20),
        (
            "map_has",
            "let v = h.m.get(1); if v.contains_key(5) { return 1; } return 0;",
            1,
        ),
        ("string", "let v = h.t.get(1); return v.len();", 3),
        ("string_key", "let v = h.o.get(\"k\"); return v[0];", 20),
    ];
    for (name, body, value) in rows {
        let ways = [
            (
                "local",
                format!("fn score() -> i64 {{ let h = mk(); {body} }}\n"),
            ),
            (
                "given",
                format!(
                    "fn of(h: H) -> i64 {{ {body} }}\nfn score() -> i64 {{ return of(mk()); }}\n"
                ),
            ),
        ];
        for (way, text) in ways {
            let program = format!("import std.map;\nimport std.string;\n{FIELDS}{text}");
            assert_build(&format!("map_field_{name}_{way}"), &program, &[], value);
        }
    }
}
