// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A text key of a map or a set is found by its bytes.
//!
//! `map<string, V>` compared the bytes of a key; `map<String, V>`, `set<String>` and an alias
//! compared two addresses, so a key that the program makes at run time was not found.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test map_text_key_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, assert_native_equal_or_refused, assert_refused};

/// `cut("xbobx")` is a new record with the bytes `bob`.
const TEXT: &str = "import std.string;\ntype Key = String;\nstruct Bag { m: map<String, i64> }\n\
    fn cut(a: String) -> String { return string_slice(a, 1, 4); }\n\
    fn mk() -> map<String, i64> { let m: map<String, i64> = {\"bob\": 5}; return m; }\n\
    fn of(m: map<String, i64>, k: String) -> i64 { return m.get(k); }\n";

/// `score()` is 5 when the key is found.
const FOUND: &[(&str, &str)] = &[
    (
        "get",
        "let m: map<String, i64> = {\"bob\": 5}; return m.get(key);",
    ),
    (
        "get_small",
        "let m: map<string, i64> = {\"bob\": 5}; return m.get(key);",
    ),
    (
        "contains",
        "let m: map<String, i64> = {\"bob\": 5}; if m.contains_key(key) { return 5; } return 1;",
    ),
    (
        "inserted",
        "let mut m: map<String, i64> = {}; m.insert(key, 5); return m.get(\"bob\");",
    ),
    (
        "both_made",
        "let mut m: map<String, i64> = {}; m.insert(key, 5); return m.get(cut(\"abobb\"));",
    ),
    ("parameter", "return of(mk(), key);"),
    ("result", "let m = mk(); return m.get(key);"),
    ("receiver", "return mk().get(key);"),
    (
        "field",
        "let b: Bag = Bag { m: mk() }; return b.m.get(key);",
    ),
    (
        "alias",
        "let m: map<Key, i64> = {\"bob\": 5}; return m.get(key);",
    ),
    (
        "set",
        "let mut s: set<String> = {}; s.add(\"bob\"); if s.contains(key) { return 5; } return 1;",
    ),
    (
        "set_has",
        "let mut s: set<String> = {}; s.add(key); if s.has(\"bob\") { return 5; } return 1;",
    ),
    // Another key is not found.
    (
        "absent",
        "let m: map<String, i64> = {\"bib\": 7}; if m.contains_key(key) { return 1; } \
         return m.get(key) + 5;",
    ),
];

fn text_program(body: &str) -> String {
    format!("{TEXT}fn score() -> i64 {{ let key: String = cut(\"xbobx\"); {body} }}\n")
}

#[test]
fn a_text_key_is_found_by_its_bytes() {
    for (name, body) in FOUND {
        assert_build(&format!("text_key_{name}"), &text_program(body), &[], 5);
    }
}

#[test]
fn a_text_key_has_one_meaning_on_both_back_ends() {
    for (name, body) in &FOUND[..4] {
        let main = text_program(body).replace("fn score", "fn found");
        let main = format!("{main}fn score() -> i64 {{ return found() - 4; }}\n");
        assert_native_equal_or_refused(&format!("text_key_native_{name}"), &main, &[]);
    }
}

/// A struct of the program with the name `String` is a record: no key of a map.
#[test]
fn an_own_string_is_no_text() {
    let main = "struct String { a: i64 }\nfn score() -> i64 {\n    let mut m: map<String, i64> = {};\n    \
        let s: String = String { a: 3 };\n    m.insert(s, 5);\n    return m.get(s);\n}\n";
    assert_refused(
        "text_key_own_string",
        main,
        &[],
        &["E2001", "has no keys of type"],
    );
}
