// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `q.name` of a std module means the std definition under `mindc test` of one file, as in the
//! build, also when the file has a function or a binding of that name.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports"
//!                   --test qualified_std_in_test_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

const TARGET: &str = "qualified_std_in_test_run";

/// `score()` of `program` is `expected` under `mindc test` and in the MLIR executable.
fn assert_score(stem: &str, program: &str, expected: i64) {
    let source = |want: i64| {
        format!(
            "{program}\nfn main() -> i64 {{\n    return score();\n}}\n\n#[test]\nfn parity() \
             {{\n    let got: i64 = score();\n    assert got == {want}, \"score\";\n}}\n"
        )
    };
    let (status, log) = legs::eval_test(TARGET, stem, &source(expected));
    assert_eq!(status, 0, "{stem}: mindc test must give {expected}:\n{log}");
    let wrong = format!("{stem}_wrong");
    let (status, log) = legs::eval_test(TARGET, &wrong, &source(expected + 1));
    assert_ne!(status, 0, "{stem}: a wrong score must fail:\n{log}");
    if let Some(code) = legs::mlir_exit(TARGET, stem, &source(expected)) {
        assert_eq!(i64::from(code), expected, "{stem}: the executable");
    }
}

/// Every spelling of the qualifier calls std; the bare call stays the file's own function.
#[test]
fn a_qualified_call_is_the_std_function() {
    let program = r#"import std.detmath;
import std.detmath as m;

fn log(x: f64) -> f64 {
    return x + 1000.0;
}

fn score() -> i64 {
    let named: i64 = if detmath.log(1.0) < 1.0 { 1 } else { 0 };
    let alias: i64 = if m.log(1.0) < 1.0 { 2 } else { 0 };
    let colon: i64 = if m::log(1.0) < 1.0 { 4 } else { 0 };
    let dotted: i64 = if std.detmath.log(1.0) < 1.0 { 8 } else { 0 };
    let own: i64 = if log(1.0) > 1000.0 { 16 } else { 0 };
    named + alias + colon + dotted + own
}
"#;
    assert_score("call", program, 31);
}

/// A constant of the file, and a local of the same name, do not answer for `json.MAX_DEPTH`.
#[test]
fn a_qualified_constant_is_the_std_constant() {
    let program = r#"import std.json;

const MAX_DEPTH: i64 = 1;

fn score() -> i64 {
    let file: i64 = MAX_DEPTH;
    let by_file: i64 = json.MAX_DEPTH - 500;
    let MAX_DEPTH: i64 = 2;
    let by_local: i64 = json::MAX_DEPTH - 500;
    file + by_file + by_local * 4 + MAX_DEPTH * 64
}
"#;
    assert_score("constant", program, 1 + 12 + 48 + 128);
}
