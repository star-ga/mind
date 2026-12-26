// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of an operand of an integer operation, in the build and in `mindc test`.
//!
//! Each program here ran with a wrong value: the sign or the width of one operand was lost, or
//! the check took a call that the build could not write.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test int_operand_types_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused};

const LSEEK: &str = "extern \"C\" { fn lseek(fd: i32, off: i64, whence: i32) -> u64; }\n";

/// Mutant: a `&u64` keeps its borrow type, so the comparison is signed.
#[test]
fn a_borrow_of_an_integer_keeps_sign_and_width() {
    let main = "fn over(p: &u64) -> i64 { if p > 5 { return 1; } return 2; }
fn more(p: &u8) -> i64 { let r: i64 = p + 200; return r; }
fn score() -> i64 {
    let x: u64 = 0 - 1;
    let y: u8 = 100;
    let z: i64 = y;
    if more(&y) != 44 { return 2; }
    if z + 200 != 300 { return 3; }
    return over(&x);
}";
    assert_both("borrowed", main, &[], 1);
}

/// Mutant: `arith` takes the left operand when it is a `bool`, so no wrap happens.
#[test]
fn a_bool_on_the_left_takes_no_width_away() {
    let main = "fn score() -> i64 {
    let a: u8 = 255;
    let n: i64 = 3;
    let r = (n > 0) + a;
    let l = a + (n > 0);
    if r == 0 && l == 0 { return 1; }
    return 2;
}";
    assert_both("bool_left", main, &[], 1);
}

/// Mutant: the result of a load has no type, so it takes the `u8` beside it.
#[test]
fn a_load_beside_a_narrow_operand_stays_wide() {
    let main = "fn score() -> i64 {
    let p = __mind_alloc(8);
    __mind_store_i64(p, 1000);
    let b: u8 = 1;
    let r: i64 = __mind_load_i64(p) + b;
    if r != 1001 { return 2; }
    return 1;
}";
    assert_both("loaded", main, &[], 1);
}

/// A byte of `bytes` is read as an `i64` from 0 to 255. Mutant: it is a `u8`, so the first byte of
/// a number is shifted away.
#[test]
fn a_number_is_read_out_of_bytes() {
    let main = "fn score() -> i64 {
    let b: bytes = [1, 2];
    let n = (b[0] << 8) | b[1];
    let m = b[0] * 256 + b[1];
    if n != m { return 1; }
    return n - 200;
}
";
    assert_both("bytes_number", main, &[], 58);
}

/// Mutant: `const B = A` gets no type from a typed `A`, so the comparison is signed.
#[test]
fn a_second_name_of_a_typed_constant_has_its_type() {
    let main = "const A: u64 = 18446744073709551615;
const B = A;
const C = B;
const N = 7;
const M = N;
fn score() -> i64 {
    if M + N != 14 { return 2; }
    if B > 5 && C > 5 { return 1; }
    return 3;
}";
    assert_both("const_chain", main, &[], 1);
}

/// Mutant: the `u64` result of a C function is read as a signed word.
#[test]
fn the_u64_result_of_a_c_function_reads_unsigned() {
    let main = format!(
        "{LSEEK}fn score() -> i64 {{
    if lseek(-1, 0, 0) > 5 {{
        let y: u64 = lseek(-1, 0, 0);
        if y > 5 && (lseek(-1, 0, 0) as i64) < 0 {{ return 1; }}
        return 2;
    }}
    return 3;
}}"
    );
    assert_both("foreign_u64", &main, &[], 1);
}

/// Mutant: no count of the arguments of an `extern` call at the check.
#[test]
fn a_c_call_with_a_wrong_number_of_arguments_is_refused() {
    let few = format!("{LSEEK}fn score() -> i64 {{ return lseek(0, 0) as i64; }}");
    assert_refused("foreign_few", &few, &[], &["E2005", "takes 3 argument(s)"]);
    let none = "extern \"C\" { fn printf(f: *const u8, ...) -> i32; }
fn score() -> i64 { return printf() as i64; }";
    assert_refused("foreign_none", none, &[], &["E2005", "at least 1"]);
    // The right neighbour: a function of the module has the name of the C function.
    let own = "fn getpid(n: i64) -> i64 { return n + 1; }
fn score() -> i64 { return getpid(4); }";
    assert_both("own_name", own, &[], 5);
}
