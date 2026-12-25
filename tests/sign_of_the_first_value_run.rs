// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `let mut n = -1;` without a written type is an `i64`, also when a later line gives `n` a
//! `u64`: the first value is below zero in each comparison, division and print. The assignment
//! has the warning that it has in a variable with the written type.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test sign_of_the_first_value_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{legs, project_parity};

const T: &str = "sign_of_the_first_value_run";

/// The head of each program: a `u64` of the program and one of a C function.
const HEAD: &str = "extern \"C\" { fn strtoull(p: i64, e: i64, b: i32) -> u64 }\n\
                    fn count() -> u64 { return 9; }\n";

const ROWS: &[(&str, &str, i64)] = &[
    (
        "a_branch_that_never_runs",
        "let mut n = -1; if p == 0 { n = count(); } if n < 0 { return 7; } return 1;",
        7,
    ),
    (
        "a_branch_with_a_c_function",
        "let mut n = -1; if p == 0 { n = strtoull(p, 0, 10 as i32); } if n < 0 { return 7; } return 1;",
        7,
    ),
    (
        "a_branch_that_runs",
        "let mut n = -1; if p == 5 { n = count(); } if n < 0 { return 7; } return n as i64;",
        9,
    ),
    (
        "divided_before_the_loop_gives_another",
        "let mut n = -8; let mut i = 0; while i < 1 { if n / 2 == -4 { return 7; } n = count(); i = i + 1; } return 1;",
        7,
    ),
    (
        "asked_in_the_loop",
        "let mut n = -1; let mut i = 0; while i < 3 { if n < 0 { n = count(); } i = i + 1; } return n as i64;",
        9,
    ),
];

#[test]
fn a_name_that_starts_below_zero_is_signed_in_both_engines() {
    for (stem, body, want) in ROWS {
        let src = format!("{HEAD}fn score() -> i64 {{ let p: i64 = 5; {body} }}\n");
        project_parity::assert_both(stem, &src, &[], *want);
    }
}

/// `if a < m { m = a }` with a `u64` asks for the least one: there `-1` is the largest number.
const LEAST: &str = "fn least(a: u64, b: u64) -> i64 { let mut m = -1; if a < m { m = a; } \
                     if m > b { m = b; } return m as i64; }\n";

#[test]
fn a_least_one_that_starts_at_the_largest_number_is_found() {
    let src = format!("{LEAST}fn score() -> i64 {{ return least(9, 4); }}\n");
    project_parity::assert_both("least", &src, &[], 4);
    let src = format!("{LEAST}fn main() -> i64 {{ return least(9, 4); }}\n");
    let (rc, out) = legs::check(T, "least_named", &src);
    assert_eq!(rc, 0, "{out}");
    // The text does not say that this -1 is the largest number: the warning does.
    assert_eq!(out.matches("::sign_change]").count(), 1, "{out}");
    assert!(out.contains("it is a `u64`"), "{out}");
}

/// A checksum starts with all bits set: nothing asks for the sign of its `-1`, so it is a `u64`.
#[test]
fn a_checksum_that_starts_with_all_bits_shifts_as_a_u64() {
    let sum = |start: &str| {
        format!(
            "fn sum(v: array<u8>) -> u64 {{ let mut c{start}; for b in v {{ c = c ^ (b as u64); \
             let mut k = 0; while k < 8 {{ c = (c >> 1) ^ 7809847782465536322; k = k + 1; }} }} \
             return c }}\n"
        )
    };
    let written = sum(": u64 = 18446744073709551615").replace("fn sum(", "fn written(");
    let src = format!(
        "{}{written}fn score() -> i64 {{ let v: array<u8> = [1, 2, 200]; \
         if sum(v) == written(v) {{ return 6 }} return 5 }}\n",
        sum(" = -1")
    );
    project_parity::assert_both("checksum", &src, &[], 6);
}

#[test]
fn the_assignment_has_the_warning_of_a_written_type() {
    for (stem, body, _) in ROWS {
        let src = format!("{HEAD}fn main() -> i64 {{ let p: i64 = 5; {body} }}\n");
        let (rc, out) = legs::check(T, stem, &src);
        assert_eq!(rc, 0, "{stem}: {out}");
        assert_eq!(out.matches("::sign_change]").count(), 1, "{stem}: {out}");
    }
    // A first value that is not below zero is the `u64` itself, and nothing changes its sign.
    let body = "let mut n = 0; if p == 0 { n = count(); } if n > 5 { return 7; } return 1;";
    let src = format!("{HEAD}fn main() -> i64 {{ let p: i64 = 5; {body} }}\n");
    let (rc, out) = legs::check(T, "from_zero", &src);
    assert!(rc == 0 && !out.contains("::sign_change]"), "{out}");
}
