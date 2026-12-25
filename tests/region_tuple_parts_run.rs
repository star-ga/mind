// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A part of a tuple that is a number leaves a `region`; a part that is an allocation,
//! or a raw pointer kept in an `i64`, does not.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_tuple_parts_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both_true, assert_refused, check};

const DECLS: &str = "struct P { x: i64, y: i64 }
fn two(x: i64) -> i64 { return x * 2 }
fn mk() -> P { return P { x: 1, y: 2 } }
";

fn program(body: &str, want: i64) -> String {
    format!(
        "{DECLS}fn score() -> i64 {{
    let mut a: [i64; 2] = [1, 2]
    let mut n: i64 = 0
    region {{ {body} }}
    if n == {want} {{ return 1 }}
    return 0
}}
"
    )
}

const NUMBERS: &[(&str, i64, &str)] = &[
    (
        "array_elements",
        213,
        "let t = (a[1], a[0], 3)\n n = t.0 * 100 + t.1 * 10 + t.2",
    ),
    ("literals", 12, "let t = (1, 2)\n n = t.0 * 10 + t.1"),
    ("call", 23, "let t = (two(a[0]), 3)\n n = t.0 * 10 + t.1"),
    (
        "if_value",
        3,
        "let t = (a[0], 3)\n n = if t.0 > 0 { t.1 } else { 0 }",
    ),
    ("number_beside_a_record", 4, "let t = (mk(), 4)\n n = t.1"),
    ("let_pattern", 2, "let (x, y) = (1, 2)\n n = y"),
    (
        "let_pattern_of_a_binding",
        12,
        "let t = (a[0], 2)\n let (x, y) = t\n n = x * 10 + y",
    ),
    (
        "value_of_a_region",
        2,
        "let r: i64 = region { let (x, y) = (a[0], 2)\n y }\n n = r",
    ),
];

const ALLOCATIONS: &[(&str, &str)] = &[
    ("raw", "let t = (__mind_alloc(8), 1)\n n = t.0"),
    (
        "raw_by_name",
        "let q = __mind_alloc(8)\n let t = (q, 1)\n n = t.0",
    ),
    ("record", "let t = (P { x: 1, y: 2 }, 3)\n n = t.0"),
    ("record_of_a_call", "let t = (mk(), 3)\n n = t.0"),
    ("nested", "let t = ((1, 2), 3)\n n = t.0"),
    (
        "assigned_again",
        "let mut t = (1, 2)\n t = (__mind_alloc(8), 2)\n n = t.0",
    ),
    (
        "stored_into",
        "let mut t = (1, 2)\n t.0 = __mind_alloc(8)\n n = t.0",
    ),
    (
        "carried_around_a_loop",
        "let mut q: i64 = 0\n let mut i: i64 = 0\n while i < 2 { let t = (q, 1)\n n = t.0\n q = __mind_alloc(8)\n i = i + 1 }",
    ),
    ("the_tuple", "let t = (1, 2)\n n = t"),
    (
        "raw_by_pattern",
        "let (x, y) = (__mind_alloc(8), 1)\n n = x",
    ),
    ("record_by_pattern", "let (x, y) = (mk(), 3)\n n = x"),
    (
        "record_by_match",
        "match (P { x: 1, y: 2 }, 3) { (x, y) => { n = x } }",
    ),
];

#[test]
fn a_number_part_leaves_its_region() {
    for (name, want, body) in NUMBERS {
        let stem = format!("tuple_part_{name}");
        let main = program(body, *want);
        let (status, log) = check(&stem, &main, &[]);
        assert_eq!(status, 0, "{stem}: check\n{log}");
        assert_both_true(&stem, &main, &[]);
    }
}

#[test]
fn an_allocation_part_stays() {
    for (name, body) in ALLOCATIONS {
        let stem = format!("tuple_part_{name}");
        let main = program(body, 0);
        let (status, log) = check(&stem, &main, &[]);
        assert!(
            status != 0 && log.contains("safety::region_escape"),
            "{stem}: check\n{log}"
        );
        assert_refused(&stem, &main, &[], &["safety::region_escape"]);
    }
}
