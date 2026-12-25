// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A written number that the 32 bits of the value beside it do not hold is an `i64`, as a constant
//! of that value is: the result has all its digits.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test wide_number_operand_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_both;

fn run(stem: &str, decl: &str, value: &str, expected: i64) {
    // The number is compared and not returned: an exit status holds one byte only.
    let src = format!(
        "{decl}fn score() -> i64 {{ let p: i32 = 5
    let u: u32 = 5
    let r: i64 = {value}
    if r == {expected} {{ return 1 }}
    return 0 }}"
    );
    assert_both(&format!("wide_number_{stem}"), &src, &[], 1);
}

/// Mutant: each written number takes the type of the value beside it.
#[test]
fn a_number_outside_of_32_bits_keeps_its_value() {
    run("sum", "", "p + 3000000000", 3000000005);
    run("first", "", "3000000000 - p", 2999999995);
    run("product", "", "p * 1000000000000", 5000000000000);
    run("negative", "", "p + -3000000000", -2999999995);
    run("written_out", "", "p + 3000000 * 1000", 3000000005);
    run("then", "", "p + 3000000000 + 1", 3000000006);
    run("unsigned", "", "u + 5000000000", 5000000005);
    run("constant", "const K = 3000000000;\n", "p + K", 3000000005);
}

/// The control: a number that 32 bits hold takes the type of the other side, and the result wraps.
#[test]
fn a_number_of_32_bits_takes_the_type_of_the_other_side() {
    run("last", "", "p + 2147483647", -2147483644);
    run("last_unsigned", "", "u + 4294967295", 4);
}
