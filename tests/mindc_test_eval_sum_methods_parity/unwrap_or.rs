// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The argument of `unwrap_or`. A submodule of `mindc_test_eval_sum_methods_parity`.

use super::{assert_parity, mindc_test, run_native, text};

/// The argument of `unwrap_or` is evaluated once, after the receiver and before the match, also
/// when the receiver holds a value; no other table method has an argument to evaluate.
#[test]
fn an_unwrap_or_argument_is_evaluated_once_in_the_caller() {
    let pre = "fn v(x: i64) -> Result<i64, i64> { if x > 0 { return Ok(x); } return Err(7); }\n\
        fn w(xs: &mut [i64]) -> Option<i64> { xs[0] = xs[0] * 10; return None; }\n\
        fn bump(xs: &mut [i64]) -> i64 { xs[0] = xs[0] + 1; return xs[0]; }\n";
    let xs = "let mut xs: array<i64> = [1, 2]; let r: Result<i64, i64> = v(5);";
    for (name, body, want) in [
        ("ok", "return r.unwrap_or(bump(xs)) * 10 + xs[0];", 52),
        ("err", "return v(0).unwrap_or(bump(xs)) * 10 + xs[0];", 22),
        (
            "order",
            "return w(xs).unwrap_or(bump(xs)) * 10 + xs[0];",
            121,
        ),
        (
            "nested",
            "return r.unwrap_or(v(3).unwrap_or(bump(xs))) * 10 + xs[0];",
            52,
        ),
        (
            "loop",
            "let mut i: i64 = 0; while r.unwrap_or(bump(xs)) > xs[0] { i = i + 1; } return i;",
            3,
        ),
        (
            "tags",
            "return (w(xs).is_none() as i64) * 100 + (w(xs).is_some() as i64) + xs[0];",
            200,
        ),
    ] {
        let program = format!("{pre}fn score() -> i64 {{ {xs} {body} }}\n");
        assert_parity(&format!("unwrap_or_{name}"), &program, want);
    }
    let program =
        format!("{pre}fn score() -> i64 {{ let z: i64 = 0; return v(5).unwrap_or(1 / z); }}\n");
    assert_ne!(
        mindc_test("unwrap_or_trap", &program, 5).0,
        0,
        "1 / 0 stops"
    );
    if let Some(ran) = run_native("unwrap_or_trap", &program) {
        assert_eq!(
            ran.status.code(),
            Some(79),
            "the division trap:\n{}",
            text(&ran)
        );
    }
}
