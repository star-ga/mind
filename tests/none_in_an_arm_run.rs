// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `None` that stands in the arm `None => ..` is the one of its own place, and not the value that
//! the `match` reads: an `Option` of one type goes into an `Option` of another one.
//!
//! Mutant that turns the test red: `types::pattern` that gives `None` as a name.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{gives, silent};

#[test]
fn a_none_in_the_arm_of_none_has_the_type_of_its_place() {
    let conv = |from: &str, to: &str, some: &str| {
        format!(
            "fn conv(o: Option<{from}>) -> Option<{to}> {{\n    return match o {{ Some(x) => \
             Some({some}), None => None }};\n}}\n"
        )
    };
    let main = |body: &str| format!("fn main() -> i64 {{ {body} return 0; }}\n");
    let rows = [
        (
            "result",
            conv("f64", "i64", "x as i64")
                + &main("print(match conv(None) { Some(v) => v, None => 42 });"),
            "42",
        ),
        (
            "variable",
            main(
                "let o: Option<f64> = None; print(match o { Some(x) => 1, None => { \
                 let mut best: Option<i64> = None; best = Some(3); \
                 match best { Some(v) => v + 1, None => 9 } } });",
            ),
            "4",
        ),
        (
            "text",
            conv("String", "i64", "string_len(x)")
                + &main(
                    "let a: i64 = match conv(Some(\"ab\")) { Some(v) => v, None => 9 }; print(a); \
                     let b: i64 = match conv(None) { Some(v) => v, None => 9 }; print(b);",
                ),
            "2 9",
        ),
    ];
    for (row, program, want) in rows {
        let row = format!("none_in_an_arm_{row}");
        gives(&row, &program, &[], want);
        silent(&row, &program, &[], "warning");
    }
}
