// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `for k in m` over a map or a set gives each key in the order of insertion.
//!
//! The loop read the record of a map as the record of an array: the address of the values was the
//! number of rounds, so each loop over a map that was not empty read foreign memory. A borrowed
//! map, a `Map` of std and the bytes of a string were read so too.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test map_for_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, printed_text};
use libmind::{eval::lower, parser};

/// A name, the body of `form()` and its value. A body that ends with a loop returns `s`.
type Form = (&'static str, &'static str, i64);

const DECLS: &str = "struct P { x: i64, y: i64 }
struct B { m: map<i64, i64>, q: set<string> }
const T: map<i64, i64> = { 7: 4, 9: 5 }
fn mk() -> map<i64, i64> { return { 7: 4, 9: 5, 11: 6 } }
fn first(m: map<i64, i64>) -> i64 {
    for k in m { if k > 7 { return k } }
    return 0
}
struct R { n: i64, t: string }
fn text() -> string { return \"abc\" }
fn has(t: string, b: i64) -> i64 {
    for c in t { if c == b { return 1 } }
    return 0
}
";

/// A name, the type of the parameter, what a round adds to `s` times a power, and that power.
const FOLDS: [(&str, &str, &str, i64); 12] = [
    ("over", "map<i64, i64>", "x", 100),
    ("over_at", "&map<i64, i64>", "x", 100),
    ("lengths", "map<string, i64>", "string_len(x)", 100),
    ("lengths_at", "&map<string, i64>", "string_len(x)", 100),
    ("names", "set<string>", "string_len(x)", 100),
    ("set_at", "&set<i64>", "x", 100),
    ("of_std", "Map", "x", 100),
    ("count", "string", "1", 1),
    ("bytes", "string", "x", 1000),
    ("bytes_of", "String", "x", 1000),
    ("bytes_at", "&string", "x", 1000),
    ("bytes_in", "&str", "x", 1000),
];

fn folds() -> String {
    let fold = |(name, ty, term, by): (&str, &str, &str, i64)| {
        format!(
            "fn {name}(t: {ty}) -> i64 {{\n let mut s: i64 = 0\n \
             for x in t {{ s = s * {by} + {term} }}\n return s\n}}\n"
        )
    };
    FOLDS.map(fold).concat()
}

/// `score()` is 1 when the form returns `want`.
fn program(body: &str, want: i64) -> String {
    format!(
        "{DECLS}{}fn form() -> i64 {{\n let mut s: i64 = 0\n {body}\n}}\nfn score() -> i64 {{\n \
         if form() == {want} {{ return 1 }}\n return 0\n}}\n",
        folds()
    )
}

fn assert_forms(group: &str, forms: &[Form]) {
    for (name, body, want) in forms {
        let stem = format!("map_for_{group}_{name}");
        let end = if body.ends_with('}') {
            "\n return s"
        } else {
            ""
        };
        assert_build(&stem, &program(&format!("{body}{end}"), *want), &[], 1);
    }
}

/// The ways that the compiler knows the type of the collection.
const WAYS: &[Form] = &[
    (
        "local",
        "let m: map<i64, i64> = { 7: 4, 9: 5 }\n for k in m { s = s * 100 + k }",
        709,
    ),
    (
        "inserted",
        "let mut m: map<i64, i64> = {}\n m.insert(7, 4)\n m.insert(9, 5)\n for k in m { s = s * 100 + k }",
        709,
    ),
    ("parameter", "return over(mk())", 70911),
    (
        "field",
        "let b: B = B { m: mk(), q: {} }\n for k in b.m { s = s * 100 + k }",
        70911,
    ),
    ("result", "for k in mk() { s = s * 100 + k }", 70911),
    (
        "let_of_a_result",
        "let m = mk()\n for k in m { s = s * 100 + k }",
        70911,
    ),
    (
        "second_name",
        "let m: map<i64, i64> = mk()\n let n = m\n for k in n { s = s * 100 + k }",
        70911,
    ),
    (
        "element",
        "let a: array<map<i64, i64>> = [mk(), { 13: 1 }]\n for m in a { for k in m { s = s * 100 + k } }",
        7091113,
    ),
    ("constant", "for k in T { s = s * 100 + k }", 709),
    (
        "literal",
        "for k in { 7: 4, 9: 5 } { s = s * 100 + k }",
        709,
    ),
    (
        "literal_of_a_set",
        "for k in { 7, 9 } { s = s * 100 + k }",
        709,
    ),
    (
        "in_parentheses",
        "for k in ({ 7: 4, 9: 5 }) { s = s * 100 + k }",
        709,
    ),
    (
        "set",
        "let mut q: set<i64> = {}\n q.add(7)\n q.add(9)\n for k in q { s = s * 100 + k }",
        709,
    ),
];

/// A key has its declared type, not the one of a value.
const KEYS: &[Form] = &[
    ("strings", "return lengths({ \"ab\": 4, \"cde\": 5 })", 203),
    (
        "string_equal",
        "let m: map<string, i64> = { \"ab\": 4, \"cde\": 5 }\n for k in m { if k == \"cde\" { s = s + 10 } else { s = s + 1 } }",
        11,
    ),
    (
        "string_fields",
        "let m: map<string, i64> = { \"ab\": 4, \"cde\": 5 }\n for k in m { s = s * 10 + k.len }\n for k in { \"abcd\": 1, \"e\": 2 } { s = s * 10 + k.len }",
        2341,
    ),
    (
        "string_inserted",
        "let mut m: map<string, i64> = {}\n m.insert(\"ab\", 4)\n m.insert(\"cde\", 5)\n for k in m { if k == \"cde\" { s = s + 10 } else { s = s + 1 } }",
        11,
    ),
    (
        "string_get",
        "let m: map<string, i64> = { \"ab\": 4, \"cde\": 5 }\n for k in m { s = s * 10 + m.get(k) }",
        45,
    ),
    (
        "string_set",
        "let mut q: set<string> = {}\n q.add(\"ab\")\n q.add(\"cde\")\n return names(q)",
        203,
    ),
    (
        "string_set_field",
        "let mut b: B = B { m: {}, q: {} }\n b.q.add(\"cde\")\n for k in b.q { s = s + k.len }",
        3,
    ),
    (
        "of_records",
        "let m: map<i64, P> = { 7: P { x: 3, y: 1 }, 9: P { x: 4, y: 2 } }\n for k in m { let p: P = m.get(k)\n s = s + k + p.x }",
        23,
    ),
    (
        "unsigned",
        "let m: map<u64, i64> = { 18446744073709551615: 1, 9: 1 }\n for k in m { if k > 5 { s = s + 1 } }",
        2,
    ),
    (
        "beside_unsigned_values",
        "let m: map<i64, u64> = { -1: 1, 9: 1 }\n for k in m { if k > 5 { s = s + 1 } }",
        1,
    ),
];

/// The rounds and the ways out of the loop.
const ROUNDS: &[Form] = &[
    (
        "none",
        "let m: map<i64, i64> = {}\n for k in m { s = s + 1 }",
        0,
    ),
    (
        "ten",
        "let mut m: map<i64, i64> = {}\n for i in 0..10 { m.insert(i, 1) }\n for k in m { s = s * 10 + k }",
        123456789,
    ),
    (
        "break",
        "let m = mk()\n for k in m { if k == 9 { break }\n s = s * 100 + k }",
        7,
    ),
    (
        "continue",
        "let m = mk()\n for k in m { if k == 9 { continue }\n s = s * 100 + k }",
        711,
    ),
    ("return", "return first(mk())", 9),
    (
        "two_maps",
        "let m = mk()\n let n: map<i64, i64> = { 10: 4, 22: 5 }\n for k in m { for j in n { s = s + k * j } }",
        864,
    ),
    // The number of rounds is read once, and the loop keeps the record that it began with.
    (
        "insert_in_the_body",
        "let mut m: map<i64, i64> = { 1: 1, 2: 1, 3: 1, 4: 1 }\n for k in m { m.insert(k + 10, 1)\n s = s * 10 + k }\n return s * 10 + m.length",
        12348,
    ),
    (
        "region",
        "let m = mk()\n region { for k in m { s = s * 100 + k } }",
        70911,
    ),
    (
        "array_beside",
        "let m = mk()\n let a: array<i64> = [5, 7]\n for k in m { s = s * 100 + k }\n for x in a { s = s * 10 + x }",
        7091157,
    ),
];

/// A round over a string reads the byte that `string_get_byte` gives.
const TEXTS: &[Form] = &[
    ("parameter", "return bytes(\"abc\")", 97098099),
    ("record", "return bytes_of(\"abc\")", 97098099),
    ("borrow", "let t = \"ab\"\n return bytes_at(&t)", 97098),
    ("nine", "for c in \"abcdefghi\" { s = s + c }", 909),
    (
        "field",
        "let r = R { n: 1, t: \"ab\" }\n for c in r.t { s = s + c }",
        195,
    ),
    ("result", "for c in text() { s = s + c }", 294),
    (
        "break",
        "for c in text() { if c == 98 { break }\n s = s + c }",
        97,
    ),
    ("return", "return has(\"abc\", 99)", 1),
    (
        "element",
        "let a: array<string> = [\"a\", \"bc\"]\n for c in a[1] { s = s * 1000 + c }",
        98099,
    ),
    (
        "part",
        "for t in \"a+bc\".split(\"+\") { for c in t { s = s * 1000 + c } }",
        97098099,
    ),
    (
        "key",
        "let m: map<string, i64> = { \"a\": 4, \"bc\": 5 }\n for t in m { for c in t { s = s * 1000 + c } }",
        97098099,
    ),
    ("accent", "return bytes_in(\"\u{e9}\")", 195169),
];

/// A borrow, and a record of `std.map`.
const BORROWS: &[Form] = &[
    ("map", "let m = mk()\n return over_at(&m)", 70911),
    (
        "strings",
        "let m: map<string, i64> = { \"ab\": 4, \"cde\": 5 }\n return lengths_at(&m)",
        203,
    ),
    ("set", "let q: set<i64> = { 7, 9 }\n return set_at(&q)", 709),
    (
        "local",
        "let m = mk()\n let r = &m\n for k in r { s = s * 100 + k }",
        70911,
    ),
    (
        "std",
        "return of_std(map_insert(map_insert(map_new(), 7, 1), 9, 1))",
        709,
    ),
    (
        "std_local",
        "let m = map_insert(map_insert(map_new(), 7, 1), 9, 1)\n for k in m { s = s * 100 + k }",
        709,
    ),
];

/// These gave the right value before too: the rounds were counted right, or there was none.
const KEPT: &[Form] = &[
    (
        "count",
        "return 1000 * count(\"abcdefghi\") + 10 * count(\"a\") + count(\"\")",
        9010,
    ),
    ("no_byte", "return bytes(\"\") + has(\"\", 97)", 0),
    (
        "no_key",
        "let m: map<i64, i64> = {}\n return over_at(&m) + of_std(map_new())",
        0,
    ),
];

/// The record of a program that has the name of one of std. It is laid out as an array.
fn own_record(name: &str) -> String {
    format!(
        "struct {name} {{ addr: i64, len: i64, cap: i64 }}\nfn score() -> i64 {{\n \
         let a: i64 = __mind_alloc(16)\n __mind_store_i64(a, 7)\n __mind_store_i64(a + 8, 9)\n \
         let m = {name} {{ addr: a, len: 2, cap: 2 }}\n let mut s: i64 = 0\n \
         for k in m {{ s = s * 10 + k }}\n return s\n}}\n"
    )
}

#[test]
fn a_string_gives_its_bytes() {
    assert_forms("text", TEXTS);
}

#[test]
fn a_borrow_and_a_record_of_std_give_the_keys() {
    assert_forms("borrow", BORROWS);
}

#[test]
fn a_right_loop_keeps_its_value() {
    assert_forms("kept", KEPT);
    for name in ["Map", "String"] {
        assert_build(&format!("map_for_own_{name}"), &own_record(name), &[], 79);
    }
}

#[test]
fn each_way_to_name_the_collection() {
    assert_forms("way", WAYS);
}

#[test]
fn a_key_has_its_declared_type() {
    assert_forms("key", KEYS);
}

#[test]
fn the_rounds_and_the_ways_out() {
    assert_forms("round", ROUNDS);
}

#[test]
fn a_key_is_printed_as_its_type() {
    let body = "let m: map<string, i64> = { \"ab\": 4, \"cde\": 5 }\n for k in m { print(k) }\n \
                for k in mk() { print(k) }\n let mut n: map<i64, i64> = {}\n n.insert(5, 1)\n \
                for k in n { print(k) }\n return 0";
    if let Some(text) = printed_text("map_for_print", &program(body, 0)) {
        // `print` of a text writes no line end; `print` of a number writes one.
        assert_eq!(text, "abcde7\n9\n11\n5\n");
    }
}

/// The IR of `form()` alone, as text.
fn lowered(body: &str) -> String {
    let source = format!("fn form() -> i64 {{\n let mut s: i64 = 0\n {body}\n return s\n}}\n");
    let module = parser::parse(&source).expect("the program parses");
    let ir = lower::lower_to_ir(&module).expect("lowering");
    // The instructions only: the module also carries the signatures of std, `vec_len` among them.
    format!("{:?}", ir.instrs)
}

#[test]
fn a_map_is_read_as_a_map_and_an_array_as_an_array() {
    let map = lowered("let m: map<i64, i64> = { 7: 4 }\n for k in m { s = s + k }");
    let set = lowered("let mut q: set<i64> = {}\n for k in q { s = s + k }");
    for ir in [map, set] {
        assert!(ir.contains("map_len") && ir.contains("map_key_at"), "{ir}");
        assert!(!ir.contains("vec_len") && !ir.contains("vec_get"), "{ir}");
    }
    let text = lowered("for c in \"ab\" { s = s + c }");
    assert!(
        text.contains("__mind_load_i8") && !text.contains("vec_get"),
        "{text}"
    );
    let array = lowered("let a: array<i64> = [7]\n for k in a { s = s + k }");
    assert!(
        array.contains("vec_len") && array.contains("vec_get"),
        "{array}"
    );
    assert!(!array.contains("map_"), "{array}");
}
