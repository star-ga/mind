// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One name in two `module` blocks of a file: a block whose own enum, alias or function would give
//! another value than the last one of that name is refused, and every other pair stays.
//!
//! Mutant: `duplicate_blocks::other_value` that gives `false` turns the enum rows red.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{gives, refused};

/// The block `geo` with these items, the block `art` with those, and the sum of `ga` and `gb`.
fn blocks(geo: &str, art: &str) -> String {
    format!(
        "module geo {{ {geo} }}\nmodule art {{ {art} pub fn gb() -> i64 {{ return 0; }} }}\n\
         fn main() -> i64 {{ print(ga() + gb()); return 0; }}\n"
    )
}

const BY_PLACE: &str = "enum M { V { x: i64, y: i64 }, N } pub fn ga() -> i64 { let m = M::V(3, 7); return match m { M::V { x, y } => x * 10 + y, _ => 0, }; }";
const BY_NAME: &str = "enum M { V { x: i64, y: i64 }, N } pub fn ga() -> i64 { let m = M::V { x: 3, y: 7 }; return match m { M::V { x, y } => x * 10 + y, _ => 0, }; }";
const PART: &str = "enum M { V(i64), N } pub fn ga() -> i64 { let n: i64 = 300; let m = M::V(n); return match m { M::V(x) => x, _ => 0, }; }";
const UNITS: &str = "enum M { A, B } pub fn ga() -> i64 { let m = M::B; return match m { M::A => 0, M::B => 1, }; }";
const ALIAS: &str = "type T = i64; pub fn ga() -> i64 { let x: T = 300; return x; }";
const HELPER: &str = "fn h() -> i64 { return 5; } pub fn ga() -> i64 { return h(); }";

#[test]
fn a_block_that_would_read_the_declaration_of_another_one_is_refused() {
    let rows = [
        (
            "order",
            BY_PLACE,
            "enum M { V { y: i64, x: i64 }, N }",
            "enum",
        ),
        ("part", PART, "enum M { V(u8), N }", "enum"),
        ("alias", ALIAS, "type T = u8;", "type alias"),
        (
            "function",
            HELPER,
            "fn h() -> i64 { return 9; }",
            "function",
        ),
    ];
    for (row, geo, art, what) in rows {
        let said = format!("duplicate {what} declaration");
        let row = format!("block_{row}");
        refused(&row, &blocks(geo, art), &[], "E2035", &said);
    }
}

#[test]
fn a_pair_that_gives_the_same_value_stays() {
    let rows = [
        ("alone", BY_PLACE, "", "37"),
        (
            "another_name",
            BY_PLACE,
            "enum K { V { y: i64, x: i64 }, N }",
            "37",
        ),
        (
            "by_name",
            BY_NAME,
            "enum M { V { y: i64, x: i64 }, N }",
            "37",
        ),
        ("units", UNITS, "enum M { B, A }", "1"),
        ("same_alias", ALIAS, "type T = i64;", "300"),
        (
            "another_function",
            HELPER,
            "fn k() -> i64 { return 9; }",
            "5",
        ),
    ];
    for (row, geo, art, want) in rows {
        gives(&format!("block_{row}"), &blocks(geo, art), &[], want);
    }
}
