// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function that ends with a push or an insert gives the collection that took the entry. When
//! that is not of the type of the result, the line is refused (E2001): the program would read a
//! list as a map, or an address as a number. A result that is a list, or that is written as an
//! alias, is refused by the older rule of the list results (E2032) where it applies.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test collection_end_kind_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{Modules, assert_build, assert_refused};

const BAG: &str = "struct Bag { ids: map<i64, i64>, xs: array<i64>, tags: set<i64> }\n\
    struct Out { bag: Bag, all: array<array<i64>> }\n";
const MAKE: &str = "    let m: map<i64, i64> = {}\n    let a: array<i64> = []\n    \
    let s: set<i64> = {}\n    let b: Bag = Bag { ids: m, xs: a, tags: s }\n";

/// `g` has the parameter `b: Bag`, the result `of` and the lines `end`; `score()` calls it.
fn ended(of: &str, end: &str) -> String {
    format!(
        "{BAG}fn g(b: Bag) -> {of} {{ {end} }}\nfn score() -> i64 {{\n{MAKE}    let r = g(b)\n    \
         return r.length\n}}"
    )
}

/// Catches: a result that is only asked to be some collection.
#[test]
fn another_collection_is_refused() {
    for (name, of, end) in [
        ("list_as_map", "map<i64, i64>", "b.xs.push(7)"),
        ("map_as_set", "set<i64>", "b.ids.insert(1, 7)"),
        ("set_as_map", "map<i64, i64>", "b.tags.insert(7)"),
        ("key", "map<string, i64>", "b.ids.insert(1, 7)"),
        ("value", "map<i64, string>", "b.ids.insert(1, 7)"),
        ("set_element", "set<string>", "b.tags.add(7)"),
        (
            "in_if",
            "map<i64, i64>",
            "if 1 == 1 { b.xs.push(7) } else { b.ids }",
        ),
        (
            "in_arm",
            "map<i64, i64>",
            "match 1 { 1 => { b.xs.push(7) } _ => { b.ids } }",
        ),
        ("returned", "map<i64, i64>", "return b.xs.push(7)"),
    ] {
        assert_refused(name, &ended(of, end), &[], &["E2001"]);
    }
    for (name, of) in [("element", "array<u8>"), ("nested", "array<array<i64>>")] {
        assert_refused(name, &ended(of, "b.xs.push(7)"), &[], &["E2032"]);
    }
}

/// Catches: an alias, a parameter, a local, a field of a field, an element or a method that is
/// not typed.
#[test]
fn another_collection_is_refused_in_each_place() {
    let score = "fn score() -> i64 { return 0 }";
    for (name, items) in [
        (
            "parameter",
            "fn g(a: array<i64>) -> map<i64, i64> { a.push(7) }",
        ),
        (
            "local",
            "fn g() -> map<i64, i64> {\n    let a: array<i64> = []\n    a.push(7)\n}",
        ),
        (
            "field_of_field",
            "fn g(o: Out) -> map<i64, i64> { o.bag.xs.push(7) }",
        ),
        (
            "element",
            "fn g(o: Out) -> map<i64, i64> { o.all[0].push(7) }",
        ),
        (
            "method",
            "fn out_put(o: Out) -> map<i64, i64> { o.bag.xs.push(7) }",
        ),
    ] {
        assert_refused(name, &format!("{BAG}{items}\n{score}"), &[], &["E2001"]);
    }
    let far: Modules = &[("lib_a", "pub struct B { v: array<i64> }\n")];
    let main = format!("use lib_a\nfn g(b: B) -> set<i64> {{ b.v.push(7) }}\n{score}");
    assert_refused("far_type", &main, far, &["E2001"]);
}

/// Catches: the collection of exactly the type of the result refused.
#[test]
fn the_collection_of_the_result_type_stays() {
    assert_build("list", &ended("array<i64>", "b.xs.push(7)"), &[], 1);
    assert_build("map", &ended("map<i64, i64>", "b.ids.insert(1, 7)"), &[], 1);
    assert_build("set", &ended("set<i64>", "b.tags.add(7)"), &[], 1);
    let generic = "fn g<T>(a: array<T>, x: T) -> array<T> { a.push(x) }\n\
         fn score() -> i64 {\n    let a: array<i64> = []\n    let r = g(a, 4)\n    return r[0]\n}";
    assert_build("generic", generic, &[], 4);
}

/// Catches: a function that stores on one way only refused where its value is read.
#[test]
fn a_store_on_one_way_only_keeps_the_value() {
    let score = "fn score() -> i64 {\n    let v: array<i64> = []\n    return note(5, v)\n}";
    for (name, f) in [
        ("one_way_if", "if k > 0 { k } else { v.push(0) }"),
        ("one_way_return", "if k > 0 { return k }\n    v.push(0)"),
    ] {
        let main = format!("fn note(k: i64, v: array<i64>) -> i64 {{ {f} }}\n{score}");
        assert_build(name, &main, &[], 5);
    }
    let both = "fn put(m: map<i64, i64>, k: i64, v: i64) -> i64 {\n    if v < 0 { return -1 }\n    \
                m.insert(k, v)\n}\nfn score() -> i64 {\n    let m: map<i64, i64> = map_new()\n    \
                if put(m, 1, -5) == -1 { return 7 }\n    return 0\n}";
    assert_build("two_way", both, &[], 7);
    let each = "fn note(k: i64, v: array<i64>) -> i64 { if k > 0 { v.push(k) } else { v.push(0) } }\n\
                fn score() -> i64 {\n    let v: array<i64> = []\n    return note(5, v)\n}";
    assert_refused("each_way", each, &[], &["E2300"]);
}
