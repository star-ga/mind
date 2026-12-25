// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `Map` and a `String` of std grow in place: the build and `mindc test` give the same value
//! after an insert and a push, by every name of the record.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test std_grows_in_place_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Outcome, assert_both, eval_outcome};

#[test]
fn a_map_keeps_what_is_inserted() {
    let assigned = "import std.map;\nfn score() -> i64 { let mut m = map_new();\n\
        m = map_insert(m, 3, 4); m = map_insert(m, 5, 6); return map_len(m) * 10 + map_get(m, 5); }";
    assert_both("grows_map", assigned, &[], 26);
    // Past the first capacity, then the value of a key that is there.
    let grown = "import std.map;\nfn score() -> i64 { let mut m = map_new(); let mut i: i64 = 0;\n\
        while i < 20 { m = map_insert(m, i, i * 3); i = i + 1; }\n\
        m = map_insert(m, 4, 100); return map_len(m) + map_get(m, 4) + map_get(m, 19); }";
    assert_both("grows_map_past_capacity", grown, &[], 177);
}

#[test]
fn a_map_that_a_function_fills_is_the_map_of_the_caller() {
    let main = "import std.map;\n\
        fn put(m: Map, k: i64) -> i64 { let n = map_insert(m, k, k + 1); return map_len(n); }\n\
        fn score() -> i64 { let m = map_new(); let a = put(m, 5); let b = put(m, 6);\n\
        return map_len(m) * 100 + a * 10 + b + map_get(m, 6); }";
    assert_both("grows_map_of_the_caller", main, &[], 219);
}

#[test]
fn a_string_keeps_its_bytes() {
    let bytes = "import std.string;\nfn score() -> i64 { let mut s = string_new(); let mut i: i64 = 0;\n\
        while i < 40 { s = string_push_byte(s, 65 + i); i = i + 1; }\n\
        return string_len(s) + string_get_byte(s, 39); }";
    assert_both("grows_string", bytes, &[], 144);
    let joined = "import std.string;\n\
        fn score() -> i64 { let mut s = string_push_byte(string_new(), 65);\n\
        let mut t = string_push_byte(string_new(), 66); t = string_push_byte(t, 67);\n\
        s = string_push_str(s, t); return string_len(s) * 50 + string_get_byte(s, 2); }";
    assert_both("grows_string_by_a_string", joined, &[], 217);
}

#[test]
fn every_name_of_a_map_and_of_a_string_sees_the_change() {
    let second = "import std.map;\nimport std.string;\n\
        fn score() -> i64 { let m = map_new(); let other = m; let n = map_insert(m, 3, 4);\n\
        let s = string_new(); let t = s; let u = string_push_byte(s, 65);\n\
        return map_len(other) * 100 + map_get(other, 3) * 10 + string_len(t) + map_len(n)\n\
        + string_len(u); }";
    assert_both("grows_second_name", second, &[], 143);
    let field = "import std.map;\nimport std.string;\n\
        struct Holder { id: i64, names: Map, text: String }\n\
        fn score() -> i64 { let mut h = Holder { id: 1, names: map_new(), text: string_new() };\n\
        h.names = map_insert(h.names, 3, 4); h.text = string_push_byte(h.text, 65);\n\
        h.text = string_push_byte(h.text, 66);\n\
        return map_len(h.names) * 100 + map_get(h.names, 3) * 10 + string_len(h.text); }";
    assert_both("grows_by_a_field", field, &[], 142);
}

/// The place counts by the declaration, not by the order of the literal.
#[test]
fn a_word_of_a_record_is_its_declared_field() {
    let own = "struct Pair { first: i64, second: i64 }\n\
        fn score() -> i64 { let p = Pair { second: 7, first: 5 }; let q = p;\n\
        __mind_store_i64(p + 8, 9);\n\
        return __mind_load_i64(p) * 30 + __mind_load_i64(q + 8) * 10 + q.second; }";
    assert_both("word_of_a_record", own, &[], 249);
    let inner = "struct Pair { first: i64, second: i64 }\nstruct Outer { id: i64, pair: Pair }\n\
        fn score() -> i64 { let o = Outer { id: 1, pair: Pair { first: 5, second: 7 } };\n\
        __mind_store_i64(o.pair + 8, 9); return __mind_load_i64(o.pair + 0) * 10 + o.pair.second; }";
    assert_both("word_of_an_inner_record", inner, &[], 59);
}

/// Past the last field, and inside of one, there is no word of the record.
#[test]
fn a_place_that_is_no_field_stays_an_error() {
    for (name, offset) in [("past", 16), ("inside", 4)] {
        let main = format!(
            "struct Pair {{ first: i64, second: i64 }}\n\
             fn score() -> i64 {{ let p = Pair {{ first: 5, second: 7 }};\n\
             let word = __mind_load_i64(p + {offset}); return 1; }}"
        );
        let outcome = eval_outcome(&format!("no_word_{name}"), &main, &[]);
        assert!(matches!(outcome, Outcome::Refused(_)), "{name} is accepted");
    }
}
