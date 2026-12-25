// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions of std that read a list, a map or a byte of a text give an `i64`. The value has
//! the smaller type that the collection declares, so a place of that type takes it without a cast.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test small_element_read_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, check};

fn body(statements: &str) -> String {
    format!("use std.vec;\nuse std.map;\nfn score() -> i64 {{\n    {statements}\n}}")
}

#[test]
fn a_place_of_the_type_of_the_element_takes_the_read() {
    for (stem, statements, expected) in [
        (
            "vec_i32",
            "let v: Vec<i32> = vec_push(vec_new(), 7)\n    let r: i32 = vec_get(v, 0)\n    return r as i64",
            7,
        ),
        (
            "array_u8",
            "let v: array<u8> = [200, 7]\n    let r: u8 = vec_get(v, 0)\n    return r as i64",
            200,
        ),
        (
            "wider_place",
            "let v: array<i8> = [5, 6]\n    let r: i16 = vec_get(v, 1)\n    return r as i64",
            6,
        ),
        (
            "map_value",
            "let mut m: map<i64, i32> = {}\n    m.insert(1, 7)\n    let r: i32 = map_get(m, 1)\n    return r as i64",
            7,
        ),
        (
            "map_with_a_capital",
            "let mut m: Map<i64, i32> = map_new()\n    m = map_insert(m, 4, 77)\n    let r: i32 = map_get(m, 4)\n    return r as i64",
            77,
        ),
        (
            "sum",
            "let v: array<i32> = [5, 6]\n    let mut s: i32 = 0\n    for i in 0..2 { s = s + vec_get(v, i) }\n    return s as i64",
            11,
        ),
        (
            "byte_sums",
            "let s: string = \"q7\"\n    let mut h: u32 = 7\n    h = h * 31 + string_get_byte(s, 0)\n    let c: u8 = s.get_byte(0) | 32\n    let d: u8 = string_get_byte(s, 1) - 48\n    return (h as i64) - 217 + (c as i64) - 100 + (d as i64)",
            133,
        ),
        (
            "map_entry",
            "let mut m: map<i32, u8> = {}\n    m.insert(3, 200)\n    let v: u8 = map_value_at(m, 0)\n    let k: i32 = map_key_at(m, 0)\n    return (v as i64) + (k as i64)",
            203,
        ),
    ] {
        assert_build(&format!("small_{stem}"), &body(statements), &[], expected);
    }
}

#[test]
fn a_byte_of_a_text_fits_a_u8() {
    let main = "struct Cell { b: u8 }
fn at(s: string, i: i64) -> u8 { return string_get_byte(s, i) }
fn wide(b: u8) -> i64 { return b as i64 }
fn score() -> i64 {
    let s: string = \"abc\"
    let first: u8 = (string_get_byte(s, 0))
    let mut last: u8 = 0
    last = string_get_byte(s, 2)
    let cell = Cell { b: string_get_byte(s, 1) }
    let mut all: array<u8> = []
    all.push(string_get_byte(s, 1))
    let ends = wide(first) + wide(last) + wide(string_get_byte(s, 0))
    return ends - wide(at(s, 0)) - wide(cell.b) + wide(all[0])
}";
    assert_build("small_byte", main, &[], 97 + 99);
}

#[test]
fn a_smaller_place_still_needs_the_cast() {
    for (stem, statements) in [
        (
            "wide_element",
            "let v: array<i64> = [300]\n    let r: u8 = vec_get(v, 0)",
        ),
        (
            "smaller_place",
            "let v: array<i32> = [300]\n    let r: u8 = vec_get(v, 0)",
        ),
        (
            "signed_byte",
            "let s: string = \"ab\"\n    let r: i8 = string_get_byte(s, 0)",
        ),
        (
            "sum_of_wide",
            "let v: array<i64> = [300]\n    let r: u8 = vec_get(v, 0) + 1",
        ),
    ] {
        let main = body(&format!("{statements}\n    return r as i64"));
        let (rc, log) = check(&format!("small_{stem}"), &main, &[]);
        assert_ne!(rc, 0, "{stem}: {log}");
        assert_eq!(log.matches("E2001").count(), 1, "{stem}: {log}");
    }
}

#[test]
fn a_length_goes_into_a_smaller_place_with_a_word() {
    for (stem, statements) in [
        (
            "text",
            "let s: string = \"ab\"\n    let r: i32 = string_len(s)",
        ),
        ("method", "let s: string = \"ab\"\n    let r: u8 = s.len()"),
        (
            "list",
            "let v: array<i64> = [4, 5]\n    let r: i32 = v.len()",
        ),
        (
            "sum",
            "let v: array<i64> = [4]\n    let mut r: i32 = 1\n    r = r + v.len()",
        ),
    ] {
        let main = body(&format!("{statements}\n    return r as i64"));
        let (rc, log) = check(&format!("small_length_{stem}"), &main, &[]);
        assert_eq!(rc, 0, "{stem}: {log}");
        assert_eq!(
            log.matches("[type_check::narrowing]").count(),
            1,
            "{stem}: {log}"
        );
        assert_build(&format!("small_length_{stem}_run"), &main, &[], 2);
    }
}
