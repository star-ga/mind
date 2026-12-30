// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value that is one of two integer types has the wider one: an `if`, a `match`, the element of
//! an array and the payload of an `Option` or a `Result`. A narrower place refuses it, `E2001`,
//! and a wider one takes the whole number. A literal takes the type of the other value.
//!
//! Mutant: `one_type` gives no type for two integer types, and each refused row passes.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!        --test arm_width_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;
use common::project_parity::assert_both;

const T: &str = "arm_width_run";

const LETS: &str = "let c: i64 = 1\n let wide: i64 = 300\n let thin: u8 = 1\n \
                    let high: u32 = 3000000000\n let low: i32 = 1";

/// A body behind [`LETS`] that stores a wider value in a narrower place, and the code.
const REFUSED: &[(&str, &str)] = &[
    (
        "let x = if c == 0 { thin } else { wide }\n let y: u8 = x",
        "E2001",
    ),
    (
        "let x = match c { 0 => low, _ => high }\n let y: i32 = x",
        "E2001",
    ),
    ("let a = [wide, thin]\n let y: u8 = a[0]", "E2001"),
    ("let a = [thin, wide]\n let y: u8 = a[1]", "E2001"),
    (
        "let x = if c == 0 { Some(thin) } else { Some(wide) }\n let y: u8 = x.unwrap()",
        "E2001",
    ),
];

/// A body behind [`LETS`] and the value that it returns.
const RIGHT: &[(&str, i64)] = &[
    (
        "let x = if c == 0 { thin } else { wide }\n let y: i64 = x\n return y",
        300,
    ),
    (
        "let x = match c { 0 => low, _ => high }\n let y: i64 = x\n return y",
        3_000_000_000,
    ),
    ("let a = [wide, thin]\n let y: i64 = a[0]\n return y", 300),
    (
        "let x = if c == 0 { thin } else { 5 }\n let y: u8 = x\n return y as i64",
        5,
    ),
    ("let y: u8 = Some(5).unwrap()\n return y as i64", 5),
    // A written number is cut, with a warning until release 0.11.
    ("let y: u8 = Some(300).unwrap()\n return y as i64", 44),
    ("let y: u8 = Ok(300).unwrap()\n return y as i64", 44),
    ("let y: i64 = Some(300).unwrap()\n return y", 300),
    (
        "let o = if c == 0 { None } else { Some(wide) }\n return o.unwrap_or(1)",
        300,
    ),
];

#[test]
fn a_narrower_place_refuses_the_wider_of_two_types() {
    for (at, (body, code)) in REFUSED.iter().enumerate() {
        let source = format!("fn main() -> i64 {{\n {LETS}\n {body}\n return y as i64\n}}\n");
        let (rc, out) = legs::check(T, &format!("refused_{at}"), &source);
        assert!(rc != 0 && out.contains(code), "{body}: {rc} {out}");
    }
}

#[test]
fn a_place_that_holds_both_types_takes_the_whole_number() {
    for (at, (body, want)) in RIGHT.iter().enumerate() {
        let main = format!(
            "fn inner() -> i64 {{\n {LETS}\n {body}\n}}\n\
             fn score() -> i64 {{ if inner() == {want} {{ return 1 }}\n return 2 }}\n"
        );
        assert_both(&format!("arm_{at}"), &main, &[], 1);
    }
}
