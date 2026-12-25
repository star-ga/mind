// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A type in brackets, `(i64)`, is that type at each place of a type. The tuple of one has a
//! comma, `(i64,)`, as its value `(43,)` has one.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test type_in_brackets_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_both;

/// Name, the source with `score`, its value.
const RIGHT: [(&str, &str, i64); 7] = [
    (
        "result",
        "fn h() -> (i64) { return 1; }\nfn score() -> i64 { return h() + 1; }",
        2,
    ),
    (
        "parameter",
        "fn h(a: (i64)) -> i64 { return a + 1; }\nfn score() -> i64 { return h(4); }",
        5,
    ),
    (
        "let",
        "fn score() -> i64 { let a: (i64) = 6; return a + 1; }",
        7,
    ),
    (
        "element",
        "fn score() -> i64 { let a: array<(i64)> = [1, 2]; return a[0] + a[1]; }",
        3,
    ),
    (
        "field",
        "struct P { x: (i64) }\nfn score() -> i64 { let p = P { x: 8 }; return p.x + 1; }",
        9,
    ),
    (
        "twice",
        "fn h() -> ((i64)) { return 3; }\nfn score() -> i64 { return h() + 1; }",
        4,
    ),
    (
        "tuple_of_one",
        "fn h() -> (i64,) { return (43,); }\nfn score() -> i64 { let t = h(); return t.0; }",
        43,
    ),
];

#[test]
fn a_type_in_brackets_is_that_type() {
    for (name, source, value) in RIGHT {
        assert_both(&format!("type_in_brackets_{name}"), source, &[], value);
    }
}
