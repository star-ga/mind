// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name that a pattern or a tuple `let` binds has the type of its own value, also when a constant
//! map has the same name: `len` is the length of the list. The type is the one that a function or
//! a `let` declares.
//!
//! Mutant: `declared` in src/eval/hidden_const.rs reads no name, and the rows with a `let` are red.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!        --test hidden_constant_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_build;

const ITEMS: &str = "const row: map<i64, i64> = { 1: 10 };\n\
    fn made() -> Option<(array<i64>, i64)> {\n let v: array<i64> = [5, 6, 7]\n return Some((v, 1))\n}\n";

#[test]
fn a_bound_name_has_the_type_of_its_own_value() {
    for (name, body) in [
        (
            "payload_of_a_let",
            "let o: Option<array<i64>> = Some(v)\n return match o { Some(row) => row.len(), None => 0 }",
        ),
        (
            "payload_of_a_tuple",
            "return match made() { Some((row, extra)) => row.len() + extra - extra, None => 0 }",
        ),
        (
            "tuple_of_a_let",
            "let pair: (array<i64>, i64) = (v, 1)\n let (row, extra) = pair\n return row.len() + extra - extra",
        ),
        (
            "error_of_a_let",
            "let r: Result<i64, array<i64>> = Err(v)\n return match r { Err(row) => row.len(), Ok(n) => n }",
        ),
        // The twin: the constant itself.
        ("the_constant", "return row.len() + v.len() - 1"),
    ] {
        let main =
            format!("{ITEMS}fn score() -> i64 {{\n let v: array<i64> = [5, 6, 7]\n {body}\n}}\n");
        assert_build(&format!("hidden_{name}"), &main, &[], 3);
    }
}
