// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `Result` is never an `Option`: a value of one that is stored where the other one is declared is
//! refused. The build read the payload, and `mindc test` took the arm `None`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_refused;

/// `(name, program)`.
const RESULT_FOR_AN_OPTION: &[(&str, &str)] = &[
    (
        "ok_in_a_list_of_options",
        r#"fn score() -> i64 { let mut v: array<Option<i64>> = []; v.push(Ok(7)); let o: Option<i64> = v[0]; return match o { Some(x) => x, None => 9 }; }"#,
    ),
    (
        "ok_of_a_record_for_some",
        r#"struct P { x: i64 }
fn x_of(p: P) -> i64 { return p.x; }
fn score() -> i64 { let mut v: array<Option<P>> = []; v.push(Ok(P { x: 5 })); let o: Option<P> = v[0]; return match o { Some(p) => x_of(p), None => 9 }; }"#,
    ),
    (
        "result_of_a_call_for_an_option",
        r#"fn get() -> Result<i64, i64> { return Ok(5); }
fn score() -> i64 { let mut v: array<Option<i64>> = []; v.push(get()); let o: Option<i64> = v[0]; return match o { Some(x) => x, None => 9 }; }"#,
    ),
];

#[test]
fn an_ok_where_an_option_is_declared_is_refused() {
    for (name, program) in RESULT_FOR_AN_OPTION {
        assert_refused(&format!("limit_{name}"), program, &[], &["E2001"]);
    }
}
