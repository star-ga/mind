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
