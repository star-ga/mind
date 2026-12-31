// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a map gives has its type in each place, a key is a number or a text, and the functions of
//! `std.map` find a key by the rule of the methods. Each refused program has a right twin.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test map_types_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, assert_refused};

const HEAD: &str = "import std.map;\nimport std.string;\nstruct A { x: i64 }\n\
    struct B { y: i64, z: i64 }\nenum Color { Red, Blue }\n\
    fn num(x: i64) -> i64 { return x; }\nfn of_b(m: map<i64, B>) -> i64 { return m.len(); }\n";

fn program(body: &str) -> String {
    format!("{HEAD}fn score() -> i64 {{\n {body}\n}}\n")
}

fn holds(rows: &[(&str, &str)]) {
    for (name, body) in rows {
        assert_build(&format!("map_types_{name}"), &program(body), &[], 1);
    }
}

/// Release 0.10.8 did not know the record that the call gives, and no build reads it.
fn unread(name: &str, body: &str) {
    assert_refused(
        &format!("map_types_{name}"),
        &program(body),
        &[],
        &["E6009"],
    );
}

fn refused(rows: &[(&str, &str)], needle: &str) {
    for (name, body) in rows {
        let stem = format!("map_types_no_{name}");
        assert_refused(&stem, &program(body), &[], &["E2001", needle]);
    }
}

const MAP: &str = "let mut m: map<i64, i64> = {1: 3};";
const TEXTS: &str = "let mut m: map<i64, String> = {1: \"abc\"};";

#[test]
fn a_function_of_std_map_finds_the_key_of_a_method() {
    holds(&[
        (
            "insert_by_method",
            "let mut m: map<String, i64> = {};\n let a: String = \"abc\";\n m.insert(a, 1);\n \
             return map_get(m, a) * map_contains_key(m, a);",
        ),
        (
            "insert_by_name",
            "let mut m: map<String, i64> = {};\n \
             m = map_insert(m, string_slice(\"xabc\", 1, 4), 1);\n \
             m = map_insert(m, string_slice(\"abcx\", 0, 3), 5);\n \
             if m.len() == 1 && m.get(\"abc\") == 5 { return 1; }\n return 0;",
        ),
        (
            "record_of_std",
            "let mut m: map<String, i64> = {};\n for i in 0..40 { \
             m.insert(string_push_i64(string_new(), i), i); }\n let r: Map = m;\n \
             let k: String = string_push_i64(string_new(), 33);\n \
             if map_get(r, k) == 33 && map_contains_key(r, k) == 1 { return 1; }\n return 0;",
        ),
        (
            "set",
            "let mut s: set<String> = {};\n s.add(\"a\");\n \
             return map_contains_key(s, string_slice(\"ba\", 1, 2));",
        ),
    ]);
}

#[test]
fn a_collection_that_a_map_gives_is_no_number() {
    let set = "let a: set<i64> = {1, 2};";
    let rows = [
        (
            "remove",
            format!("{MAP}\n let x: i64 = m.remove(1);\n return x;"),
        ),
        (
            "clear",
            format!("{MAP}\n let x: i64 = m.clear();\n return x;"),
        ),
        (
            "keys",
            format!("{MAP}\n let x: i64 = m.keys();\n return x;"),
        ),
        (
            "values",
            format!("{MAP}\n let x: i64 = m.values();\n return x;"),
        ),
        (
            "union",
            format!("{set}\n let x: i64 = a.union(a);\n return x;"),
        ),
        ("result", format!("{MAP}\n return m.remove(1);")),
        ("argument", format!("{MAP}\n return num(m.remove(1));")),
        (
            "field",
            format!("{MAP}\n let a: A = A {{ x: m.remove(1) }};\n return a.x;"),
        ),
        (
            "name",
            format!("{MAP}\n let r = m.remove(1);\n let x: i64 = r;\n return x;"),
        ),
        (
            "assigned",
            format!("{MAP}\n let mut x: i64 = 0;\n x = m.remove(1);\n return x;"),
        ),
        (
            "condition",
            format!("{MAP}\n if m.remove(1) {{ return 1; }}\n return 0;"),
        ),
        (
            "not",
            format!("{MAP}\n if !m.remove(1) {{ return 1; }}\n return 0;"),
        ),
        (
            "inner_map",
            "let i: map<i64, i64> = {};\n let m: map<i64, map<i64, i64>> = {};\n \
             let x: i64 = m.get_or(1, i);\n return x;"
                .to_string(),
        ),
    ];
    let rows: Vec<(&str, &str)> = rows.iter().map(|(n, b)| (*n, b.as_str())).collect();
    refused(&rows, "map gives");
    // The rule of a place that is narrower than an address comes first.
    let body = format!("{MAP}\n let x: bool = m.remove(1);\n if x {{ return 1; }}\n return 0;");
    refused(&[("bool", &body)], "gets the address of a map");
    holds(&[
        (
            "statement",
            &format!("{MAP}\n m.remove(1);\n m.insert(2, 1);\n return m.get(2);"),
        ),
        (
            "same_type",
            &format!("{MAP}\n let n: map<i64, i64> = m.remove(1);\n return n.len() + 1;"),
        ),
        (
            "address",
            &format!(
                "{MAP}\n let h: i64 = m.remove(1) as i64;\n if h != 0 {{ return 1; }}\n return 0;"
            ),
        ),
        (
            "numbers",
            &format!("{MAP}\n let x: i64 = m.values()[0];\n return x - m.get(1) + m.keys()[0];"),
        ),
    ]);
}

#[test]
fn a_text_or_a_record_that_a_map_gives_is_no_number() {
    let recs = "let mut m: map<i64, A> = {};\n m.insert(1, A { x: 5 });\n let mut t: i64 = 0;";
    let set = "let a: set<String> = {\"a\", \"b\"};\n let mut t: i64 = 0;";
    let rows = [
        (
            "loop_text",
            format!(
                "{TEXTS}\n let mut t: i64 = 0;\n for v in m.values() {{ t += v; }}\n return t;"
            ),
        ),
        (
            "loop_record",
            format!("{recs}\n for v in m.values() {{ t += v; }}\n return t;"),
        ),
        (
            "element",
            format!("{TEXTS}\n let x: i64 = m.values()[0];\n return x + 1;"),
        ),
        (
            "default",
            format!("{TEXTS}\n return m.get_or(1, \"x\") + 0;"),
        ),
        (
            "key",
            "let m: map<String, i64> = {\"a\": 1};\n return m.keys()[0] + 0;".to_string(),
        ),
        (
            "loop_set",
            format!("{set}\n for x in a.union(a) {{ t = t + x; }}\n return t;"),
        ),
        (
            "loop_place",
            format!("{set}\n for x in a.union(a) {{ t = x; }}\n return t;"),
        ),
        (
            "loop_key",
            "let m: map<String, i64> = {\"a\": 1};\n let mut t: i64 = 0;\n for k in m { t += k; }\n return t;"
                .to_string(),
        ),
        ("bits", format!("{TEXTS}\n return m.get_or(1, \"x\") & 7;")),
        (
            "get",
            format!("{TEXTS}\n let v: i64 = m.get(1);\n return v + 1;"),
        ),
        ("get_argument", format!("{TEXTS}\n return num(m.get(1));")),
    ];
    let rows: Vec<(&str, &str)> = rows.iter().map(|(n, b)| (*n, b.as_str())).collect();
    refused(&rows, "map gives");
    holds(&[
        (
            "text_loop",
            &format!(
                "{TEXTS}\n let mut t: i64 = 0;\n \
             for v in m.values() {{ t += string_len(v); }}\n return t - 2;"
            ),
        ),
        (
            "record_loop",
            &format!(
                "{recs}\n for k in m.keys() {{ let v: A = m.get(k); t += v.x; }}\n return t - 4;"
            ),
        ),
        (
            "into_a_list",
            &format!(
                "{TEXTS}\n let mut l: array<String> = [];\n l.push(m.get(1));\n \
             for v in m.values() {{ l.push(v); }}\n return l.len() - 1;"
            ),
        ),
        (
            "absent",
            "let m: map<i64, A> = {};\n if m.contains_key(1) == 0 { return 1; }\n return 0;",
        ),
    ]);
    unread(
        "record_values",
        &format!("{recs}\n for v in m.values() {{ t += v.x; }}\n return t - 4;"),
    );
}

#[test]
fn a_record_of_another_name_is_another_type() {
    refused(
        &[(
            "other_default",
            "let m: map<i64, B> = {};\n let b: B = m.get_or(1, A { x: 7 });\n return b.z;",
        )],
        "type",
    );
    // No line reads a field of the record: the value of 0.10.8, with a warning.
    holds(&[
        (
            "other_literal",
            "let m: map<i64, B> = {1: A { x: 7 }};\n return m.len();",
        ),
        (
            "other_insert",
            "let mut m: map<i64, B> = {};\n m.insert(1, A { x: 7 });\n return m.len();",
        ),
        (
            "other_map",
            "let m: map<i64, A> = {1: A { x: 7 }};\n return of_b(m);",
        ),
        (
            "own_record",
            "let mut m: map<i64, B> = {};\n m.insert(1, B { y: 1, z: 2 });\n \
             let b: B = m.get(1);\n return of_b(m) * b.y;",
        ),
    ]);
    unread(
        "own_default",
        "let mut m: map<i64, B> = {};\n m.insert(1, B { y: 1, z: 2 });\n \
         let b: B = m.get_or(1, B { y: 7, z: 8 });\n return of_b(m) * b.y;",
    );
}

/// An element of a list that a map gives is refused with the way out, and the way out is built.
#[test]
fn an_element_of_a_list_of_a_map_wants_a_name_for_the_list() {
    let of = |read: &str| {
        program(&format!(
            "let mut m: map<i64, array<A>> = {{}};\n m.insert(1, [A {{ x: 1 }}]);\n {read}\n return a.x;"
        ))
    };
    let direct = of("let a: A = m.get(1)[0];");
    let way = "element of a list that a map gives (give the list a name with its type first)";
    assert_refused("map_types_list_direct", &direct, &[], &["E6009", way]);
    let named = of("let v: array<A> = m.get(1);\n let a: A = v[0];");
    assert_build("map_types_list_named", &named, &[], 1);
}

#[test]
fn a_record_or_a_list_is_a_key_by_its_address() {
    refused(
        &[
            (
                "new_record_at_a_lookup",
                "let mut m: map<A, i64> = {};\n m.insert(A { x: 1 }, 5);\n return m.get(A { x: 1 });",
            ),
            (
                "number_by_name",
                "let m: map<String, i64> = {};\n return map_get(m, 5000);",
            ),
        ],
        "key",
    );
    holds(&[
        (
            "record_key",
            "let mut m: map<A, i64> = {};\n m.insert(A { x: 1 }, 5);\n return m.len();",
        ),
        (
            "record_in_a_set",
            "let mut s: set<A> = {};\n s.add(A { x: 1 });\n return s.len();",
        ),
        (
            "list_key",
            "let k: array<i64> = [1];\n let mut m: map<array<i64>, i64> = {};\n m.insert(k, 5);\n return m.len();",
        ),
        (
            "key_in_a_literal",
            "let k: A = A { x: 1 };\n let m: map<A, i64> = {k: 5};\n return m.len();",
        ),
        (
            "variant_key",
            "let mut m: map<Color, i64> = {};\n m.insert(Color.Blue, 1);\n m.insert(Color.Blue, 1);\n \
             return m.len() * m.get(Color.Blue);",
        ),
        (
            "bool_key",
            "let mut m: map<bool, i64> = {};\n m.insert(true, 1);\n return m.get(true);",
        ),
    ]);
}
