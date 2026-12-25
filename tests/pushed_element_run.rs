// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `vec_push` in `mindc test` of a project changes the record of the vector, as in the build.
//!
//! Before, `v.push(x)` gave a new record there and nothing took it: the element was lost without
//! a word. Another name of the vector did not see a `vec_push` either.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test pushed_element_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both};

const HEAD: &str = "import lists;\nimport std.vec;\nimport std.string;\n";
const LISTS: Modules = &[(
    "lists",
    "import std.vec;\npub fn helper() -> i64 { return 0; }\n\
     pub fn grow(v: Vec) -> i64 { v.push(1); return 0; }\n",
)];

/// Name, the declarations of `main.mind` behind [`HEAD`], and `score()`.
const ROWS: &[(&str, &str, i64)] = &[
    (
        "pushed_twice",
        "fn score() -> i64 { let mut v = vec_new(); v.push(1); v.push(2); return v.len() + 5; }",
        7,
    ),
    (
        "pushed_in_a_branch_of_a_loop",
        "fn score() -> i64 { let mut v = vec_new(); let mut i = 0; \
         while i < 2 { if i < 5 { v.push(i); } i = i + 1; } return v.len() + 5; }",
        7,
    ),
    (
        "pushed_on_a_field",
        "struct Bag { v: Vec }\n\
         fn score() -> i64 { let b = Bag { v: vec_new() }; b.v.push(1); return vec_len(b.v) + 5; }",
        6,
    ),
    (
        "pushed_in_a_function_at_its_end",
        "fn add(v: Vec) { v.push(1) }\n\
         fn score() -> i64 { let mut v = vec_new(); add(v); return v.len() + 5; }",
        6,
    ),
    (
        "call_by_name_on_a_parameter",
        "fn add(v: Vec) -> i64 { vec_push(v, 1); return 0; }\n\
         fn score() -> i64 { let mut v = vec_new(); add(v); return vec_len(v) + 5; }",
        6,
    ),
    (
        "seen_by_another_name",
        "fn score() -> i64 { let mut v = vec_new(); let w = v; vec_push(v, 1); \
         return vec_len(w) + 5; }",
        6,
    ),
    (
        "pushed_in_an_imported_function",
        "fn score() -> i64 { let v = vec_new(); lists.grow(v); return v.len() + 5; }",
        6,
    ),
    (
        "the_result_is_the_same_vector",
        "fn score() -> i64 { let mut v = vec_new(); let w = v.push(1); \
         return w.len() * 2 + v.len() + 5; }",
        8,
    ),
    (
        "the_result_is_assigned",
        "fn score() -> i64 { let mut v = vec_new(); v = vec_push(v, 1); return vec_len(v) + 5; }",
        6,
    ),
    (
        "seen_by_a_name_taken_between_two_pushes",
        "fn score() -> i64 { let mut v = vec_new(); v.push(1); let w = v; v.push(2); \
         return vec_len(w) * 10 + vec_len(v); }",
        22,
    ),
    (
        "two_pushes_on_a_field",
        "struct Bag { v: Vec }\n\
         fn score() -> i64 { let mut b = Bag { v: vec_new() }; b.v.push(7); b.v.push(8); \
         return vec_len(b.v) * 10 + vec_get(b.v, 1); }",
        28,
    ),
    (
        "the_elements_are_read_back",
        "fn score() -> i64 { let mut v = vec_new(); v.push(3); v.push(4); \
         return vec_get(v, 0) * 10 + vec_get(v, 1) + vec_len(v); }",
        36,
    ),
    (
        "pushed_in_a_loop_that_grows",
        "fn score() -> i64 { let mut v = vec_new(); let mut i = 0; \
         while i < 9 { v.push(i * i); i = i + 1; } return vec_get(v, 8) + v.len(); }",
        73,
    ),
    (
        "pushed_on_a_parameter",
        "fn two(v: Vec) -> i64 { v.push(5); return vec_len(v); }\n\
         fn score() -> i64 { let mut v = vec_new(); v.push(1); \
         return two(v) * 10 + vec_get(v, 0); }",
        21,
    ),
];

#[test]
fn a_pushed_element_stays() {
    for (stem, main, expected) in ROWS {
        assert_both(stem, &format!("{HEAD}{main}"), LISTS, *expected);
    }
}
