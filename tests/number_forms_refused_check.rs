// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two forms that no build could run are refused by `check`: a number with two points, and the
//! built-in `log` of an integer.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports"
//!        --test number_forms_refused_check`

#![cfg(all(feature = "std-surface", feature = "cross-module-imports"))]

mod common;
use common::legs::check;

#[track_caller]
fn refused(stem: &str, src: &str, needle: &str) {
    let (status, out) = check("number_forms_refused", stem, src);
    assert!(status != 0 && out.contains(needle), "{stem}: {out}");
}

#[test]
fn a_number_with_two_points_is_refused() {
    let src = "fn main() -> i64 {\n    let x: f64 = 1.2.3;\n    return 0;\n}\n";
    refused("two_points", src, "E1005");
}

#[test]
fn the_built_in_log_of_an_integer_is_refused() {
    let needle = "`log` takes a float";
    refused(
        "log_literal",
        "fn main() -> i64 {\n    let y = log(5);\n    return 0;\n}\n",
        needle,
    );
    let src = "fn main() -> i64 {\n    let n: i64 = 5;\n    let y = log(n);\n    return 0;\n}\n";
    refused("log_local", src, needle);
}

/// A `log` of the program keeps its meaning.
#[test]
fn a_log_of_the_program_is_called() {
    let src = "fn log(n: i64) -> i64 { n }\nfn main() -> i64 {\n    return log(5);\n}\n";
    let (status, out) = check("number_forms_refused", "own_log", src);
    assert_eq!(status, 0, "{out}");
}
