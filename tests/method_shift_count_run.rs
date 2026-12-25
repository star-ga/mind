// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An argument of a method call has the type of its parameter, as in a call of a function: a
//! shift of literals takes its count at the width of that type (`1 << 9` is 2 for a `u8`).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test method_shift_count_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_both, assert_build};

#[test]
fn a_method_of_a_trait_takes_the_count_at_the_width_of_its_parameter() {
    let source = "struct S { a: i64, }\n\
        trait T { fn low(self, x: u8) -> i64 fn put(self, k: i64, x: u16) -> i64 }\n\
        impl T for S { fn low(self, x: u8) -> i64 { return (x as i64) + self.a; }\n\
        fn put(self, k: i64, x: u16) -> i64 { return (x as i64) * 10 + k; } }\n\
        fn score() -> i64 { let c: i64 = 9; let d: i64 = 17; let s: S = S { a: 1 };\n\
        return s.low(1 << c) * 1000 + s.put(5, 1 << d) - 3000; }";
    // `mindc test` does not interpret a trait; an exit status holds values below 256.
    assert_build("trait_method", source, &[], 25);
}

#[test]
fn a_function_in_method_form_takes_it_too() {
    let source = "struct S { a: i64, }\n\
        fn s_low(s: S, x: u8) -> i64 { return (x as i64) + s.a; }\n\
        fn score() -> i64 { let c: i64 = 9; let s: S = S { a: 1 }; return s.low(1 << c); }";
    assert_both("function_method", source, &[], 3);
}

/// The argument of an `i64` parameter keeps the count at 64 bits.
#[test]
fn a_wide_parameter_keeps_the_wide_count() {
    let source = "struct S { a: i64, }\n\
        fn s_all(s: S, x: i64) -> i64 { return x + s.a; }\n\
        fn score() -> i64 { let c: i64 = 9; let s: S = S { a: 1 }; return s.all(1 << c) - 500; }";
    assert_both("wide_method", source, &[], 13);
}
