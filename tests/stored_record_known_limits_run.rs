// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Stored values of another type that are accepted with a warning and give two values. Each row here
//! is a known limit: the right answer is a refusal.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, check, eval_passes};

/// `(name, program, built, tested)`. Known limit: an `Ok` is never an `Option`, so E2001 would be
/// right. The build reads the payload, and `mindc test` takes the arm `None`.
const TWO_VALUES: &[(&str, &str, i64, i64)] = &[
    (
        "ok_in_a_list_of_options",
        r#"fn score() -> i64 { let mut v: array<Option<i64>> = []; v.push(Ok(7)); let o: Option<i64> = v[0]; return match o { Some(x) => x, None => 9 }; }"#,
        7,
        9,
    ),
    (
        "ok_of_a_record_for_some",
        r#"struct P { x: i64 }
fn x_of(p: P) -> i64 { return p.x; }
fn score() -> i64 { let mut v: array<Option<P>> = []; v.push(Ok(P { x: 5 })); let o: Option<P> = v[0]; return match o { Some(p) => x_of(p), None => 9 }; }"#,
        5,
        9,
    ),
    (
        "result_of_a_call_for_an_option",
        r#"fn get() -> Result<i64, i64> { return Ok(5); }
fn score() -> i64 { let mut v: array<Option<i64>> = []; v.push(get()); let o: Option<i64> = v[0]; return match o { Some(x) => x, None => 9 }; }"#,
        5,
        9,
    ),
];

/// A warning and no error, `built` from the program and `tested` from `mindc test`.
fn assert_two(stem: &str, program: &str, built: i64, tested: i64) {
    let (status, log) = check(&format!("{stem}_check"), program, &[]);
    assert_eq!(status, 0, "{stem}:\n{log}");
    assert!(log.contains("and this is"), "{stem}:\n{log}");
    assert_build(stem, program, &[], built);
    let (ok, log) = eval_passes(stem, program, &[], tested);
    assert!(ok, "{stem}: mindc test gives {tested}:\n{log}");
}

#[test]
fn an_ok_where_an_option_is_declared_has_two_values() {
    for (name, program, built, tested) in TWO_VALUES {
        assert_two(&format!("limit_{name}"), program, *built, *tested);
    }
}
