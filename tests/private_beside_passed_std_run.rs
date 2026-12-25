// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A module passes on a std module and a module that has a function of the same name without
//! `pub`: the name through that module is the one of std.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test private_beside_passed_std_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both};

const BOTH: &str = "pub import alpha;\npub import std.bignum_text;\n";
const PRIVATE: &str = "fn big_digit(v: i64, b: i64) -> i64 { return 200; }\n";

/// Name, the call in `score()`, `alpha`, `mid`, and `score()`.
type Row = (&'static str, &'static str, &'static str, &'static str, i64);

const TWINS: &[Row] = &[
    (
        "the_own_function_alone",
        "mid.big_digit(55, 10)",
        "pub fn big_digit(v: i64, b: i64) -> i64 { return 200; }\n",
        "pub import alpha;\n",
        200,
    ),
    (
        "the_std_function_alone",
        "mid.big_digit(55, 10)",
        "pub fn other() -> i64 { return 1; }\n",
        BOTH,
        7,
    ),
];

const PASSED_ON: &[Row] = &[
    (
        "with_the_module_word",
        "mid.big_digit(55, 10)",
        PRIVATE,
        BOTH,
        7,
    ),
    ("bare", "big_digit(55, 10)", PRIVATE, BOTH, 7),
];

fn run(rows: &[Row]) {
    for (stem, call, alpha, mid, expected) in rows {
        let main = format!("import mid;\nfn score() -> i64 {{ return {call}; }}");
        let modules: Modules = &[("alpha", *alpha), ("mid", *mid)];
        assert_both(stem, &main, modules, *expected);
    }
}

#[test]
fn one_function_of_the_name() {
    run(TWINS);
}

#[test]
fn a_function_without_pub_is_not_passed_on() {
    run(PASSED_ON);
}
