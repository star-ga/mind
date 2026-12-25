// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function that wraps a store into a field of its record, `fn stack_push(s: Stack, x: i64)`
//! with `s.items.push(x)`, stores into the list. The place of the store has the type of `s`, so
//! the push of the list was built as a call of `stack_push`: the program called itself until the
//! stack was full.
//!
//! Mutant that turns each row red: `type_of_the_store` in `src/eval/program_method.rs` is false.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test own_store_wrapper_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build};

const STACK: &str = "struct Stack { items: array<i64> }\n";
const TWO_PUSHES: &str = "fn score() -> i64 {
    let e: array<i64> = []
    let s = Stack { items: e }
    s.push(3)
";
const STORE: &str = "struct S { m: map<i64, i64>, n: i64 }\n";
const ONE_INSERT: &str = "fn score() -> i64 {
    let m: map<i64, i64> = map_new()
    let s = S { m: m, n: 0 }
    s.insert(1, 4)
    return s.m.get(1) + s.n
}
";

#[test]
fn a_wrapper_of_push_stores_into_the_list() {
    for (stem, wrapper, end, want) in [
        (
            "push_and_length",
            "fn stack_push(s: Stack, x: i64) -> i64 {\n s.items.push(x)\n return s.items.len()\n}\n",
            "    return s.push(4)\n}\n",
            2,
        ),
        (
            "push_without_a_result",
            "fn stack_push(s: Stack, x: i64) { s.items.push(x) }\n",
            "    s.push(4)\n    return s.items.len()\n}\n",
            2,
        ),
        (
            "push_by_name",
            "fn stack_push(s: Stack, x: i64) { s.items.push(x) }\n",
            "    stack_push(s, 4)\n    return s.items.len()\n}\n",
            2,
        ),
        (
            "push_in_an_impl",
            "trait Push { fn push(self, x: i64) -> i64; }\nimpl Push for Stack {\n fn push(self, x: i64) -> i64 {\n  self.items.push(x)\n  return self.items.len()\n }\n}\n",
            "    return s.push(4)\n}\n",
            2,
        ),
    ] {
        let main = format!("{STACK}{wrapper}{TWO_PUSHES}{end}");
        // A test run interprets no `impl`.
        match stem {
            "push_in_an_impl" => assert_build(stem, &main, &[], want),
            _ => assert_both(&format!("own_store_{stem}"), &main, &[], want),
        }
    }
}

/// A test run has no `insert` of a map in a field, so these are builds.
#[test]
fn a_wrapper_of_insert_and_add_stores_into_the_map_and_the_set() {
    let insert = |result: &str, end: &str| {
        format!(
            "{STORE}fn s_insert(s: S, k: i64, v: i64){result} {{\n s.m.insert(k, v)\n s.n = s.n + 1\n{end}}}\n{ONE_INSERT}"
        )
    };
    let with_result = insert(" -> i64", " return s.n\n");
    assert_build("own_store_insert", &with_result, &[], 5);
    assert_build("own_store_insert_no_result", &insert("", ""), &[], 5);
    let seen = "struct Seen { ids: set<i64>, n: i64 }
fn seen_add(s: Seen, x: i64) -> bool {
    if s.ids.contains(x) { return false }
    s.ids.add(x)
    s.n = s.n + 1
    return true
}
fn score() -> i64 {
    let e: set<i64> = {9}
    let s = Seen { ids: e, n: 0 }
    s.add(3)
    s.add(3)
    s.add(4)
    return s.n
}
";
    assert_build("own_store_add", seen, &[], 2);
}

#[test]
fn a_wrapper_of_another_file_and_a_record_inside_a_record_keep_their_methods() {
    let store = "pub struct Store { m: map<i64, i64>, n: i64 }
pub fn make() -> Store {
    let m: map<i64, i64> = map_new()
    return Store { m: m, n: 0 }
}
pub fn store_insert(s: Store, k: i64, v: i64) -> i64 {
    s.m.insert(k, v)
    s.n = s.n + 1
    return s.n
}
";
    let main = "use store
fn score() -> i64 {
    let s = store.make()
    s.insert(1, 4)
    return s.m.get(1) + s.n
}
";
    assert_build("own_store_far", main, &[("store", store)], 5);
    // The field is a record with a method of its own: that one is meant.
    let nested = "struct Inner { n: i64 }
struct Outer { inner: Inner, n: i64 }
fn inner_grow(i: Inner, x: i64) -> i64 { return i.n + x }
fn outer_grow(o: Outer, x: i64) -> i64 { return o.inner.grow(x) + o.n }
fn score() -> i64 {
    let o = Outer { inner: Inner { n: 3 }, n: 10 }
    return o.grow(4)
}
";
    assert_both("own_store_inner_record", nested, &[], 17);
}
