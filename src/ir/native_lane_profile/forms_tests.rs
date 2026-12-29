// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The small forms in the source walk and in the IR walk of the lane, each with a refused twin.

use super::*;

fn verdict(source: &str) -> Result<(), &'static str> {
    let ast = crate::parser::parse(source).expect(source);
    profile_lane_admits_source(&ast, true).map_err(|r| r.construct)?;
    let ir = crate::eval::lower_to_ir(&ast).expect(source);
    profile_lane_admits(&ast, &ir, true).map_err(|r| r.construct)
}

/// Each row is a body behind `n: i64`, `x: f64` and `b: bool`, and what the lane says about it.
fn rows(rows: &[(&str, Result<(), &'static str>)]) {
    for (body, want) in rows {
        let source = format!(
            "fn f(n: i64, x: f64, b: bool) -> i64 {{ {body} return 0; }}\n\
             fn main() -> i64 {{ return f(1, 1.0, true); }}"
        );
        assert_eq!(verdict(&source), *want, "{body}");
    }
}

#[test]
fn an_assert_takes_a_condition_of_the_lane() {
    rows(&[
        ("assert(n == 1);", Ok(())),
        ("assert n == 1, \"one\";", Ok(())),
        ("assert(b);", Ok(())),
        ("if n > 3 { assert(false); }", Ok(())),
        ("assert(x);", Err("lane.type.mismatch")),
        ("__mind_assert_fail(1, 2, 3);", Err("lane.call.arity")),
    ]);
}

#[test]
fn a_u64_is_compared_with_a_u64_and_cast_back() {
    rows(&[
        ("if (n as u64) <= (7 as u64) { return 1; }", Ok(())),
        ("let c: bool = (n as u64) != (7 as u64);", Ok(())),
        ("if (n as u64) <= 36861 { return 1; }", Ok(())),
        ("assert(7 < (n as u64));", Ok(())),
        ("if (n as u64) < -1 { return 1; }", Err("lane.type.mismatch")),
        ("return (n as u64) as i64;", Ok(())),
        (
            "if (n as u64) <= n { return 1; }",
            Err("lane.type.mismatch"),
        ),
        ("let u = n as u64;", Err("lane.source.binding_type")),
        ("return n as u64;", Err("lane.type.mismatch")),
        (
            "return ((n as u64) + (n as u64)) as i64;",
            Err("lane.binop.non_scalar"),
        ),
        (
            "if (x as u64) < (n as u64) { return 1; }",
            Err("lane.source.cast"),
        ),
    ]);
}
