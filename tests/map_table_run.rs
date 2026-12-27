// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The table of a map (`runtime-support/mind_map.mind`): its order, its keys and its size.
//!
//! The order is the one of the first insert. A text key belongs to the map: no later change of a
//! text that the program holds changes it. A record that a program fills itself is right with any
//! capacity, and one that cannot be real ends the program with the exit status 77.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test map_table_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_build;

/// Each body of `score()` gives 1.
fn holds(rows: &[(&str, &str)]) {
    for (name, body) in rows {
        let main =
            format!("import std.map;\nimport std.string;\nfn score() -> i64 {{\n{body}\n}}\n");
        assert_build(&format!("map_table_{name}"), &main, &[], 1);
    }
}

#[test]
fn the_order_is_the_one_of_the_first_insert() {
    holds(&[
        (
            "replace_remove_insert",
            "let mut m: map<i64, i64> = {3: 30, 5: 50, 9: 90, 1: 10};\n m.insert(3, 31);\n \
             m.remove(5);\n m.insert(5, 55);\n let mut s: i64 = 0;\n \
             for k in m { s = s * 10 + k; }\n \
             if s == 3915 && m.get(3) == 31 && m.get(5) == 55 { return 1; }\n return s;",
        ),
        (
            "keys_and_values",
            "let mut m: map<i64, i64> = {3: 1, 1: 2, 7: 3};\n m.remove(1);\n m.insert(2, 4);\n \
             let mut s: i64 = 0;\n for k in m.keys() { s = s * 10 + k; }\n \
             for v in m.values() { s = s * 10 + v; }\n \
             if s == 372134 { return 1; }\n return 0;",
        ),
        (
            // An index is there from 16 places on: each third key goes, the rest stays in order.
            "many_with_gaps",
            "let mut m: map<i64, i64> = {};\n for i in 0..3000 { m.insert(i * 4294967296, i); }\n \
             for i in 0..1000 { m.remove(i * 3 * 4294967296); }\n \
             let mut last: i64 = 0; let mut bad: i64 = 0;\n \
             for k in m { if k <= last { bad += 1; } last = k; }\n \
             for i in 0..3000 {\n let there = m.contains_key(i * 4294967296) == 1;\n \
             if there == (i % 3 == 0) { bad += 1; }\n \
             if there && m.get(i * 4294967296) != i { bad += 1; }\n }\n \
             if bad == 0 && m.len() == 2000 { return 1; }\n return 0;",
        ),
        (
            "cleared_and_filled_again",
            "let mut m: map<i64, i64> = {};\n for i in 0..100 { m.insert(i, i); }\n m.clear();\n \
             if m.is_empty() == 0 || m.contains_key(5) == 1 { return 0; }\n \
             for i in 0..100 { m.insert(99 - i, i); }\n \
             if m.len() == 100 && m.get(0) == 99 && m.keys().get(0) == 99 { return 1; }\n return 0;",
        ),
        (
            "ends_of_a_word",
            "let low: i64 = 0 - 9223372036854775807 - 1;\n \
             let mut m: map<i64, i64> = {};\n m.insert(low, 1); m.insert(0, 2); m.insert(0 - 1, 3);\n \
             m.insert(9223372036854775807, 4);\n for i in 1..40 { m.insert(i, 0); }\n \
             if m.get(low) * 1000 + m.get(0) * 100 + m.get(0 - 1) * 10 \
             + m.get(9223372036854775807) == 1234 { return 1; }\n return 0;",
        ),
    ]);
}

/// `n` keys of the program, made at run time. 40 of them have an index, 3 have none.
#[test]
fn a_text_key_belongs_to_the_map() {
    holds(&[
        (
            "key_grows_after_the_insert",
            "let mut bad: i64 = 0;\n for n in 0..2 {\n let mut m: map<String, i64> = {};\n \
             for i in 0..(n * 40) { m.insert(string_push_i64(string_new(), i), i); }\n \
             let mut k: String = string_slice(\"ab\", 0, 2);\n m.insert(k, 7);\n \
             k = string_push_byte(k, 99);\n \
             for q in m { if m.contains_key(q) == 0 { bad += 1; } }\n \
             if m.get(\"ab\") != 7 || m.contains_key(k) == 1 { bad += 1; }\n }\n \
             if bad == 0 { return 1; }\n return 0;",
        ),
        (
            "growing_key_is_a_new_key_each_time",
            "let mut m: map<String, i64> = {};\n let mut k: String = string_slice(\"ab\", 0, 1);\n \
             for i in 0..5 { m.insert(k, i); k = string_push_byte(k, 98); }\n \
             if m.len() == 5 && m.get(\"a\") == 0 && m.get(\"abb\") == 2 { return 1; }\n return 0;",
        ),
        (
            "key_that_the_map_gave_grows",
            "let mut bad: i64 = 0;\n for n in 0..2 {\n let mut m: map<String, i64> = {};\n \
             for i in 0..(n * 40) { m.insert(string_push_i64(string_new(), i), i); }\n \
             m.insert(\"ab\", 7);\n let ks: array<String> = m.keys();\n \
             let mut k: String = ks[m.len() - 1];\n k = string_push_byte(k, 99);\n \
             if m.get(\"ab\") != 7 || m.contains_key(k) == 1 { bad += 1; }\n \
             let again: array<String> = m.keys();\n \
             if string_len(again[m.len() - 1]) != 2 { bad += 1; }\n }\n \
             if bad == 0 { return 1; }\n return 0;",
        ),
        (
            "equal_bytes_are_one_key",
            "let t: String = \"longer than eight xx longer than eight\";\n \
             let mut m: map<String, i64> = {};\n m.insert(string_slice(t, 0, 17), 1);\n \
             m.insert(string_slice(t, 21, 38), 2);\n m.insert(\"\", 3);\n \
             m.insert(string_slice(t, 4, 4), 4);\n \
             if m.len() == 2 && m.get(\"longer than eight\") == 2 && m.get(\"\") == 4 { return 1; }\n \
             return 0;",
        ),
        (
            "removed_text_keys",
            "let mut m: map<String, i64> = {};\n \
             for i in 0..500 { m.insert(string_push_i64(string_new(), i * 37), i); }\n \
             for i in 0..250 { m.remove(string_push_i64(string_new(), i * 74)); }\n \
             let mut s: i64 = 0;\n \
             for i in 0..500 { s += m.get_or(string_push_i64(string_new(), i * 37), 0); }\n \
             if m.len() == 250 && s == 62500 { return 1; }\n return 0;",
        ),
    ]);
}

#[test]
fn a_record_that_a_program_fills_is_right() {
    let ten = "for i in 0..10 { map_insert(m, i * 3, i); }\n let mut bad: i64 = 0;\n \
        for i in 0..10 { if map_get(m, i * 3) != i || map_key_at(m, i) != i * 3 { bad += 1; } }\n \
        if bad == 0 && map_len(m) == 10 { return 1; }\n return 0;";
    holds(&[
        (
            "capacity_five",
            &format!(
                "let m: Map = Map {{ keys_addr: __mind_alloc(40), vals_addr: __mind_alloc(40), \
                 len: 0, cap: 5 }};\n {ten}"
            ),
        ),
        (
            // Each capacity that is no power of two grows to one: an index is there from 16 on.
            "each_capacity",
            "let mut bad: i64 = 0;\n for cap in 1..40 {\n \
             let m: Map = Map { keys_addr: __mind_alloc(cap * 8), vals_addr: __mind_alloc(cap * 8), \
             len: 0, cap: cap };\n for i in 0..200 { map_insert(m, i * 3, i);\n if i >= cap && (map_cap(m) & (map_cap(m) - 1)) != 0 { return 0; } }\n \
             for i in 0..200 { if map_get(m, i * 3) != i { bad += 1; } }\n \
             if map_len(m) != 200 { bad += 1; }\n }\n if bad == 0 { return 1; }\n return 0;",
        ),
        (
            "one_block",
            &format!(
                "let p: i64 = __mind_alloc(256);\n \
                 let m: Map = Map {{ keys_addr: p, vals_addr: p + 128, len: 0, cap: 16 }};\n {ten}"
            ),
        ),
        (
            // Words and texts in one record: a key is found in the way that it was written.
            "names_of_std_beside_methods",
            "let mut m: map<String, i64> = map_new();\n let a: String = \"a\";\n \
             m = map_insert(m, a, 1);\n m.insert(\"b\", 2);\n \
             for i in 0..40 { m.insert(string_push_i64(string_new(), i), i); }\n \
             if m.get(\"a\") * 10 + m.get(\"b\") == 12 && m.len() == 42 { return 1; }\n return 0;",
        ),
    ]);
}

/// The exit status 77 of a record that cannot be real, before a word of it is read.
#[test]
fn a_record_that_cannot_be_real_ends_the_program() {
    let p = "__mind_alloc(64)";
    let rows = [
        ("length_below_0", p, p, "0 - 1", "4"),
        ("length_above_capacity", p, p, "5", "4"),
        ("no_keys", "0", p, "0", "4"),
        ("no_values", p, "0", "0", "4"),
        ("capacity_below_0", p, p, "0", "0 - 1"),
        (
            "capacity_without_a_size",
            p,
            p,
            "4611686018427387904",
            "4611686018427387904",
        ),
    ];
    let calls = [
        "map_len(map_insert(m, 1, 2))",
        "map_get(m, 1)",
        "map_contains_key(m, 1)",
    ];
    for (name, keys, vals, len, cap) in rows {
        for (at, call) in calls.iter().enumerate() {
            if at > 0 && name == "capacity_without_a_size" {
                continue;
            }
            let main = format!(
                "import std.map;\nfn score() -> i64 {{\n let m: Map = Map {{ keys_addr: {keys}, \
                 vals_addr: {vals}, len: {len}, cap: {cap} }};\n return {call};\n}}\n"
            );
            assert_build(&format!("map_record_{name}_{at}"), &main, &[], 77);
        }
    }
    // A next table that no address space holds is an allocation without memory: status 70.
    let main = format!(
        "import std.map;\nfn score() -> i64 {{\n let m: Map = Map {{ keys_addr: {p}, vals_addr: {p}, \
         len: 17592186044416, cap: 17592186044416 }};\n return map_len(map_insert(m, 1, 2));\n}}\n"
    );
    assert_build("map_record_no_memory", &main, &[], 70);
    for (name, call) in [
        ("key", "map_key_at(m, 1)"),
        ("value", "map_value_at(m, 1)"),
        ("below", "map_key_at(m, 0 - 1)"),
    ] {
        let main = format!(
            "import std.map;\nfn score() -> i64 {{\n let m: Map = map_insert(map_new(), 3, 30);\n \
             return {call};\n}}\n"
        );
        assert_build(&format!("map_place_{name}"), &main, &[], 77);
    }
}

/// The time of one get does not grow with the map: this program ends in much less than a second,
/// and a walk over the pairs would take about 10^12 steps.
#[test]
fn a_million_entries() {
    holds(&[(
        "million",
        "let mut m: map<i64, i64> = {};\n for i in 0..1000000 { m.insert(i * 7919, i); }\n \
         let mut s: i64 = 0;\n for i in 0..1000000 { s += m.get(i * 7919); }\n \
         if s == 499999500000 && m.len() == 1000000 { return 1; }\n return 0;",
    )]);
}
