// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A string key that a set or map holds already is written in place.
//!
//! A second `add`, `insert` or literal entry with the same bytes changes the
//! value of the pair and adds none. Each program is built and run; the native
//! back end gives the same answer or refuses.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs::{self, Native};
use common::project_parity::assert_refused;

const TARGET: &str = "text_key_surface_run";

const SET_METHODS: &str = r#"
pub fn main() -> i64 {
    let mut s: set<string> = {}
    s.add("ab")
    s.add("ab")
    s.add("ac")
    s.insert("ac")
    return s.len * 100 + s.contains("ab") * 10 + s.contains("ac") * 2 + s.has("zz")
}
"#;

const SET_LITERAL: &str = r#"
pub fn main() -> i64 {
    let s: set<string> = { "ab", "ab", "ac" }
    return s.len * 10 + s.contains("ac")
}
"#;

const MAP_LAST_VALUE_WINS: &str = r#"
pub fn main() -> i64 {
    let mut m: map<string, i64> = { "ab": 7, "ac": 1, "ab": 8 }
    m.insert("ac", 3)
    m.insert("ad", 2)
    m.insert("ad", 4)
    let m = m.insert("ab", 9)
    return m.len * 50 + m.get("ab") * 5 + m.get("ac") + m.get("ad")
}
"#;

const BUILT_AT_RUN_TIME: &str = r#"
fn join(a: string, b: string) -> string {
    let mut out: string = string_new()
    out = string_push_str(out, a)
    return string_push_str(out, b)
}
pub fn main() -> i64 {
    let t: string = join("a", "b")
    let names: array<string> = [join("a", "b")]
    let s: set<string> = { t, "ab", join("a", "c") }
    let u: set<string> = { join("a", "b"), names[0] }
    let mut m: map<string, i64> = { "ab": 1 }
    m.insert(t, 5)
    return s.len * 100 + u.len * 30 + m.len * 10 + m.get("ab")
}
"#;

const TWO_EQUAL_TEXTS_MADE_AT_RUN_TIME: &str = r#"
fn join(a: string, b: string) -> string {
    let mut out: string = string_new()
    out = string_push_str(out, a)
    return string_push_str(out, b)
}
pub fn main() -> i64 {
    let mut s: set<string> = {}
    s.add(join("a", "b"))
    s.add(join("a", "b"))
    let mut m: map<string, i64> = {}
    m.insert(join("a", "b"), 3)
    m.insert(join("a", "b"), 4)
    return s.len * 100 + m.len * 50 + s.contains(join("a", "b")) * 10 + m.contains_key(join("a", "b")) * 5 + m.get(join("a", "b"))
}
"#;

const FIELD_PARAMETER_RETURN_CONSTANT: &str = r#"
struct Box { names: set<string>, ages: map<string, i64> }
const M: map<string, i64> = { "a": 1, "a": 2 }
fn count(s: set<string>) -> i64 {
    s.add("x")
    return s.len
}
fn make() -> set<string> {
    return { "q", "q" }
}
pub fn main() -> i64 {
    let mut b: Box = Box { names: { "a", "a" }, ages: { "k": 1, "k": 2 } }
    b.names.add("a")
    b.ages.insert("k", 3)
    let r: set<string> = make()
    return b.names.len * 100 + b.ages.len * 50 + b.ages.get("k") * 10 + count({ "x", "x" }) * 4 + r.len * 2 + M.len
}
"#;

const CAPITAL_STRING_KEYS: &str = r#"
pub fn main() -> i64 {
    let mut s: set<String> = { "ab", "ab" }
    s.add("ab")
    let mut m: map<String, i64> = {}
    m.insert("ab", 1)
    m.insert("ab", 2)
    return s.len * 100 + m.len * 10 + m.get("ab")
}
"#;

const NUMBER_KEYS: &str = r#"
pub fn main() -> i64 {
    let mut m: map<i64, i64> = { 4: 7, 4: 8 }
    m.insert(4, 9)
    let mut s: set<i64> = { 3, 3 }
    s.add(3)
    s.insert(5)
    return m.len * 100 + m.get(4) * 10 + s.len
}
"#;

const NULL_KEY: &str = r#"
pub fn main() -> i64 {
    let mut s: set<string> = {}
    s.add(0 as string)
    s.add("ab")
    s.add(0 as string)
    return s.len
}
"#;

const OWN_FUNCTION_OF_THE_RUNTIME_NAME: &str = r#"
fn map_insert_str(a: i64, b: i64, c: i64) -> i64 {
    return a + b + c
}
pub fn main() -> i64 {
    let mut s: set<string> = {}
    s.add("ab")
    s.add("ab")
    return s.len * 100 + map_insert_str(1, 2, 3)
}
"#;

const ROUNDS_OF_A_LITERAL: &str = r#"
pub fn main() -> i64 {
    let mut n: i64 = 0
    for k in { "ab", "ab", "cde" } {
        n = n + k.len()
    }
    return n
}
"#;

// A struct of the program with the name `String` is a record, not a text.
const OWN_STRING_RECORD_IN_A_LITERAL: &str = r#"
struct String { a: i64 }
pub fn main() -> i64 {
    let s: String = String { a: 3 }
    let t: String = String { a: 3 }
    let u: set<String> = { s, t, s }
    return u.len
}
"#;

// The keys of a literal are numbers here, and the printed text stands behind them.
const OWN_STRING_BEFORE_A_PRINT: &str = r#"
struct String { a: i64 }
pub fn main() -> i64 {
    let u: set<i64> = { 5, 6 }
    let t = "ab"
    print(t)
    if u.contains(5) { return 7 }
    return 8
}
"#;

// The own struct is not used: `string` is still the text of the language.
const TEXT_KEYS_BESIDE_AN_OWN_STRING: &str = r#"
struct String { a: i64 }
struct P { name: string }
fn count(s: set<string>) -> i64 { return s.length }
fn make() -> string { return "ab" }
pub fn main() -> i64 {
    let s: set<string> = { "ab", "ab", "c" }
    let m: map<string, i64> = { "ab": 1, "ab": 2, "c": 3 }
    let p: P = P { name: "ab" }
    let q: set<string> = { make(), p.name, "ab" }
    return s.length * 64 + m.length * 16 + count({ "x", "x", "y" }) * 4 + q.length
}
"#;

// Two records with equal fields are two keys, also from a function and beside a text.
const OWN_STRING_VALUES_FROM_A_FUNCTION: &str = r#"
struct String { a: i64 }
fn mk(n: i64) -> String { return String { a: n } }
pub fn main() -> i64 {
    let k: String = mk(1)
    let s: set<String> = { k, k, mk(1) }
    return s.length * 10 + k.a
}
"#;

const SHAPES: &str =
    "pub struct String { a: i64 }\npub fn mk(n: i64) -> String { return String { a: n }; }\n";

const IMPORTED_STRING: &str = r#"
use shapes;
fn score() -> i64 {
    let k = shapes.mk(1);
    let s: set<String> = { k, k, shapes.mk(1) };
    let t: set<string> = { "ab", "ab", "c" };
    return s.length * 10 + t.length;
}
"#;

fn check(stem: &str, src: &str, want: i32) {
    let Some(got) = legs::mlir_exit(TARGET, stem, src) else {
        return;
    };
    assert_eq!(got, want, "{stem}: MLIR");
    match legs::native(TARGET, stem, src) {
        Native::Ran(native) => assert_eq!(native, want, "{stem}: native"),
        Native::Refused(_) => {}
        Native::Failed(why) => panic!("{stem}: native neither ran nor refused: {why}"),
    }
}

#[test]
fn a_set_holds_a_string_once() {
    check("set_methods", SET_METHODS, 212);
    check("set_literal", SET_LITERAL, 21);
}

#[test]
fn the_last_value_of_a_string_key_wins() {
    check("map_last_value", MAP_LAST_VALUE_WINS, 202);
}

#[test]
fn a_string_built_at_run_time_is_the_same_key() {
    check("built", BUILT_AT_RUN_TIME, 245);
    check("two_built", TWO_EQUAL_TEXTS_MADE_AT_RUN_TIME, 169);
}

#[test]
fn every_position_of_a_literal_holds_a_string_once() {
    check("positions", FIELD_PARAMETER_RETURN_CONSTANT, 187);
    check("capital", CAPITAL_STRING_KEYS, 112);
    check("rounds", ROUNDS_OF_A_LITERAL, 5);
}

#[test]
fn other_keys_and_own_functions_stay_as_they_are() {
    check("numbers", NUMBER_KEYS, 192);
    check("null_key", NULL_KEY, 2);
    check("own_name", OWN_FUNCTION_OF_THE_RUNTIME_NAME, 106);
    check("own_string_print", OWN_STRING_BEFORE_A_PRINT, 7);
}

// Catches a mark that one own `String` takes from every key, and a mark on a key that is a record.
#[test]
fn an_own_struct_string_takes_no_mark_from_a_text() {
    check("text_beside_own", TEXT_KEYS_BESIDE_AN_OWN_STRING, 169);
}

// Two equal records are two addresses, so a record `String` of the program is no key.
#[test]
fn an_own_or_imported_struct_string_is_no_key() {
    let needles = ["E2001", "has no keys of type"];
    let modules = [("shapes", SHAPES)];
    assert_refused(
        "text_key_imported_string",
        IMPORTED_STRING,
        &modules,
        &needles,
    );
    for (stem, src) in [
        ("own_string", OWN_STRING_RECORD_IN_A_LITERAL),
        ("own_values", OWN_STRING_VALUES_FROM_A_FUNCTION),
    ] {
        let main = src.replace("fn main()", "fn score()");
        assert_refused(&format!("text_key_{stem}"), &main, &[], &needles);
    }
}
