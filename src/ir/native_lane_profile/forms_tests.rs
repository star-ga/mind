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
        (
            "if (n as u64) < -1 { return 1; }",
            Err("lane.type.mismatch"),
        ),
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

#[test]
fn a_minus_a_remainder_and_a_root_take_an_f64() {
    rows(&[
        ("let y = -x; let z = -(x * 2.0);", Ok(())),
        ("let y = x % 2.0; let z: f64 = 9.5 % x;", Ok(())),
        ("let mut y = x; y %= 2.0;", Ok(())),
        ("let y: f64 = sqrt(x) + sqrt(2.0);", Ok(())),
        ("let y = -b;", Err("lane.bool.width")),
        ("let y = x % n;", Err("lane.type.mismatch")),
        ("let y = x & x;", Err("lane.type.mismatch")),
        ("let y = sqrt(n);", Err("lane.type.mismatch")),
        ("let y = sqrt(x, x);", Err("lane.call.arity")),
        ("let y = cbrt(x);", Err("lane.call.unknown")),
    ]);
    let own = "fn sqrt(n: i64) -> i64 { return n; }\nfn main() -> i64 { return sqrt(6); }";
    assert_eq!(verdict(own), Ok(()));
}

#[test]
fn a_truth_value_is_negated_and_compared() {
    rows(&[
        ("if !b { return 1; }", Ok(())),
        (
            "let c: bool = !b; if c == b || c != !b { return 1; }",
            Ok(()),
        ),
        ("if !n > 0 { return 1; }", Ok(())),
        ("return !b + 1;", Err("lane.bool.width")),
        ("if b == n { return 1; }", Err("lane.bool.width")),
        ("if b < b { return 1; }", Err("lane.bool.width")),
        ("return ~b;", Err("lane.bool.width")),
        ("let mut c = b != (n >= 2); c = c == (x < 0.0);", Ok(())),
        (
            "let c = !(n == 1 && b) == b; let d = b == (c || !c);",
            Ok(()),
        ),
        ("if b == (n & 1) { return 1; }", Err("lane.bool.width")),
        ("if b == !n { return 1; }", Err("lane.bool.width")),
        ("return b + (n > 1);", Err("lane.bool.width")),
    ]);
}

#[test]
fn an_i32_parameter_is_bound_cast_and_handed_on() {
    let of = |body: &str| {
        verdict(&format!(
            "fn g(j: i32) -> i64 {{ return j as i64; }}\nfn f(k: i32, n: i64) -> i64 {{ {body} }}\n\
             fn main() -> i64 {{ return f(5, 6) + f(6 as i32, 7) + f(7.5 as i32, 8); }}"
        ))
    };
    for body in [
        "return k as i64 + n;",
        "let m = k; let o: i32 = k; return g(m) + g(o) + g(k) + g(n);",
        "let k = k as i64; return k * n;",
    ] {
        assert_eq!(of(body), Ok(()), "{body}");
    }
    for (body, key) in [
        ("return k;", "lane.type.mismatch"),
        ("return k + n;", "lane.type.mismatch"),
        ("return (k * k) as i64;", "lane.binop.non_scalar"),
        ("if k < 0 { return 1; } return 0;", "lane.type.mismatch"),
        ("return g(1.5);", "lane.type.mismatch"),
        ("return g(5 as u32);", "lane.type.mismatch"),
    ] {
        assert_eq!(of(body), Err(key), "{body}");
    }
}
