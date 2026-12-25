// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An element of an array field of a record made in a `region { }` is a number when the region
//! puts only numbers into that array: it may leave. An array that may hold an address of the
//! region, or that something else can write, keeps `safety::region_escape`.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_elements_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "region_leaves/refused_at.rs"]
mod refused_at;
use common::project_parity::assert_both;
use refused_at::assert_leaves_refused;

const DECLS: &str = "struct S { a: [i64; 2], k: i64 }\nstruct O { v: i64 }\n\
                     fn seen(s: S) -> i64 { return 0 }\n";
const OLD: &str = "let n: i64 = 3\n let o: O = O { v: 0 }\n let mut r: i64 = 0\n \
                   let out: array<i64> = [0]\n";
/// The record of the region.
const NEW: &str = "let s: S = S { a: [1, 2], k: 5 }";

/// The name of a form, its statements after `OLD` with `@` for `NEW`, and its value.
const STAYS: &[(&str, &str, i64)] = &[
    (
        "into_an_array",
        "region { @\n out[0] = s.a[0] * 10 + s.k }\n return out[0]",
        15,
    ),
    (
        "into_a_number",
        "region { @\n r = s.a[1] - s.a[0] / 1 + s.k }\n return r",
        6,
    ),
    (
        "into_a_field",
        "region { @\n o.v = s.a[1] * s.k }\n return o.v",
        10,
    ),
    (
        "compared",
        "region { @\n if s.a[0] < s.a[1] { out[0] = 1 }\n out[0] = out[0] + (s.a[0] + s.a[1]) }\n return out[0]",
        4,
    ),
    (
        "by_a_variable_index",
        "region { @\n for j in 0..2 { out[0] = out[0] + s.a[j] } }\n return out[0]",
        3,
    ),
    (
        "numbers_from_outside",
        "region { let s: S = S { a: [n, n * 2], k: 5 }\n out[0] = s.a[0] * 10 + s.a[1] }\n return out[0]",
        36,
    ),
];

/// The name of a form and its statements after `OLD`: each one is refused.
const REFUSED: &[(&str, &str)] = &[
    (
        "address_in_the_literal",
        "region { let s: S = S { a: [__mind_alloc(8), 2], k: 5 }\n out[0] = s.a[0] }",
    ),
    (
        "address_by_a_name",
        "region { let z: i64 = __mind_alloc(8)\n let s: S = S { a: [z, 2], k: 5 }\n out[0] = s.a[0] }",
    ),
    (
        "address_read_from_a_field",
        "region { let w: S = S { a: [0, 0], k: __mind_alloc(8) }\n let z: i64 = w.k\n let s: S = S { a: [z, 2], k: 5 }\n out[0] = s.a[0] }",
    ),
    (
        "address_of_the_region_around",
        "region { let z: i64 = __mind_alloc(8)\n region { let s: S = S { a: [z, 2], k: 5 }\n out[0] = s.a[0] } }",
    ),
    (
        "stored_by_index",
        "region { @\n s.a[0] = __mind_alloc(8)\n out[0] = s.a[0] }",
    ),
    (
        "stored_by_a_variable_index",
        "region { @\n for j in 0..2 { s.a[j] = __mind_alloc(8) }\n out[0] = s.a[1] }",
    ),
    (
        "stored_by_another_name_of_the_record",
        "region { @\n let t: S = s\n t.a[0] = __mind_alloc(8)\n out[0] = s.a[0] }",
    ),
    (
        "stored_by_another_name_of_the_array",
        "region { @\n let b = s.a\n b[0] = __mind_alloc(8)\n out[0] = s.a[0] }",
    ),
    (
        "array_replaced",
        "region { @\n s.a = [__mind_alloc(8), 2]\n out[0] = s.a[0] }",
    ),
    (
        "given_to_a_call",
        "region { @\n let z: i64 = seen(s)\n out[0] = s.a[0] }",
    ),
    (
        "raw_store",
        "region { @\n let z: i64 = __mind_store_i64(s.a, __mind_alloc(8))\n out[0] = s.a[0] }",
    ),
];

fn program(body: &str) -> String {
    let body = body.replace('@', NEW);
    format!("{DECLS}fn score() -> i64 {{\n {OLD} {body}\n}}\n")
}

#[test]
fn an_element_of_an_array_of_numbers_leaves_its_region() {
    for (name, body, want) in STAYS {
        assert_both(
            &format!("region_element_{name}"),
            &program(body),
            &[],
            *want,
        );
    }
}

#[test]
fn an_element_of_an_array_that_may_hold_an_address_stays_refused() {
    for (name, body) in REFUSED {
        let body = format!("{body}\n return 0");
        let stem = format!("region_element_{name}");
        let marker = if body.contains("region { let z: i64 = __mind_alloc(8)\n region") {
            "region { let z"
        } else {
            "region {"
        };
        assert_leaves_refused(&stem, &program(&body), marker, 0);
    }
}
