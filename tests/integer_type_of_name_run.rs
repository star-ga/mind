// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The integer type of a name stays with it: at a new value, beside a literal, in the bounds of
//! a range and across `i32` to `u32`. Each program gave a wrong value without a word.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test integer_type_of_name_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_both;

/// A name, the program with its `score()`, and the value of it.
type Form = (&'static str, &'static str, i64);

fn assert_forms(group: &str, forms: &[Form]) {
    for (name, source, want) in forms {
        assert_both(&format!("int_name_{group}_{name}"), source, &[], *want);
    }
}

/// Red without the cast of `keep_marks` (first form) or without the `u64` parameters in the
/// registry of the function (second form). The last two are right neighbours.
#[test]
fn a_new_value_under_a_u64_name_stays_unsigned() {
    assert_forms(
        "u64",
        &[
            (
                "inferred",
                "fn score() -> i64 { let y: u64 = 5; let mut x = y; x = 0 - 1; \
                 if x > 5 { return 1; } return 2; }",
                1,
            ),
            (
                "parameter",
                "fn top(y: u64) -> i64 { y = 0 - 1; (y >> 63) as i64 }\n\
                 fn score() -> i64 { top(5) }",
                1,
            ),
            (
                "signed",
                "fn score() -> i64 { let mut x = 5; x = 0 - 1; if x > 5 { return 1; } return 2; }",
                2,
            ),
            (
                "small",
                "fn top(y: u64) -> i64 { y = y + 2; if y > 5 { return 1; } return 2; }\n\
                 fn score() -> i64 { top(5) }",
                1,
            ),
        ],
    );
}

/// Red without the reset of the 32-bit mark in `keep_marks`.
#[test]
fn a_u32_name_from_a_call_wraps_after_a_new_value() {
    assert_forms(
        "u32",
        &[
            (
                "assigned",
                "fn id(x: u32) -> u32 { return x; }\n\
                 fn score() -> i64 { let v: u32 = 4000000000; let mut a = id(1); a = v; \
                 if (a + a) as i64 == 3705032704 { return 1; } return 2; }",
                1,
            ),
            (
                "call_again",
                "fn id(x: u32) -> u32 { return x; }\n\
                 fn score() -> i64 { let mut a = id(1); a = id(2); (a + a) as i64 }",
                4,
            ),
        ],
    );
}

/// Red without the test of the type of the local in `call`: only `mindc test` was wrong.
#[test]
fn a_number_does_not_hide_the_function_of_its_name() {
    assert_forms(
        "callee",
        &[
            (
                "u64",
                "fn top() -> u64 { return 18446744073709551615; }\n\
                 fn score() -> i64 { let top = top(); if top() > 5 { return 1; } return 2; }",
                1,
            ),
            (
                "value",
                "fn top() -> u64 { return 7; }\n\
                 fn score() -> i64 { let top = top(); (top + top()) as i64 }",
                14,
            ),
        ],
    );
}

/// Red without `unsigned_divisor`: `-1` divided as a signed number.
#[test]
fn a_negative_literal_divides_in_the_unsigned_type() {
    assert_forms(
        "divisor",
        &[
            (
                "u8",
                "fn f(a: u8) -> i64 { return (a / -1) as i64; }\n\
                 fn score() -> i64 { f(5) }",
                0,
            ),
            (
                "u32_rem",
                "fn score() -> i64 { let a: u32 = 5; (a % -1) as i64 }",
                5,
            ),
            (
                "u8_with_a_cast",
                "fn f(a: u8) -> i64 { return (a / (-1 as u8)) as i64; }\n\
                 fn score() -> i64 { f(5) }",
                0,
            ),
            (
                "u32_rem_with_a_cast",
                "fn score() -> i64 { let a: u32 = 5; (a % (-1 as u32)) as i64 }",
                5,
            ),
            (
                "signed",
                "fn score() -> i64 { let a: i8 = 5; (a / -1) as i64 + 100 }",
                95,
            ),
        ],
    );
}

/// Red without the `u64` condition of `bounds`: a field has no mark for the lowering.
#[test]
fn a_range_over_u64_fields_runs() {
    assert_forms(
        "range",
        &[
            (
                "fields",
                "struct R { a: u64, b: u64 }\n\
                 fn count(r: R) -> i64 { let mut n: i64 = 0; for i in r.a..r.b { n = n + 1; } return n; }\n\
                 fn score() -> i64 { let lo: u64 = 9223372036854775806; \
                 let hi: u64 = 9223372036854775809; count(R { a: lo, b: hi }) }",
                3,
            ),
            (
                "signed_fields",
                "struct R { a: i64, b: i64 }\n\
                 fn score() -> i64 { let r = R { a: -2, b: 3 }; let mut n: i64 = 0; \
                 for i in r.a..r.b { n = n + 1; } return n; }",
                5,
            ),
        ],
    );
}

/// Red without the widening in `store`: the cut of an `i32` value kept its 32-bit kind.
#[test]
fn an_i32_bound_as_u32_is_the_unsigned_number() {
    assert_forms(
        "i32_u32",
        &[
            (
                "negative",
                "fn f(a: i32) -> i64 { let b: u32 = a; if b > 5 { return 1; } return 2; }\n\
                 fn score() -> i64 { return f(-1); }",
                1,
            ),
            (
                "assigned",
                "fn f(a: i32) -> i64 { let mut b: u32 = 0; b = a; if b > 5 { return 1; } return 2; }\n\
                 fn score() -> i64 { return f(-1); }",
                1,
            ),
            (
                "small",
                "fn f(a: i32) -> i64 { let b: u32 = a; if b > 5 { return 1; } return 2; }\n\
                 fn score() -> i64 { return f(3); }",
                2,
            ),
        ],
    );
}
