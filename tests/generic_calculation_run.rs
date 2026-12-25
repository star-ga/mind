// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A generic function takes a calculation: its type is the one that the language gives the
//! calculation everywhere else, and an alias is the type that it names. A handle in an `i64` goes to
//! a parameter with generic parts.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test generic_calculation_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused};

const ID: &str = "fn id<T>(x: T) -> T { return x }\n";

fn run(stem: &str, top: &str, body: &str, expected: i64) {
    let src = format!("{top}{ID}fn score() -> i64 {{ {body} }}");
    assert_both(&format!("generic_calc_{stem}"), &src, &[], expected);
}

/// Mutant: a written number is an `i64` beside a typed value.
#[test]
fn a_written_number_takes_the_type_of_the_other_side() {
    run("u64", "", "let n: u64 = 3\nreturn id(n + 1) as i64", 4);
    run("first", "", "let n: u64 = 3\nreturn id(1 + n) as i64", 4);
    run("u32", "", "let n: u32 = 3\nreturn id(n + 1) as i64", 4);
    run(
        "wraps",
        "",
        "let p: u8 = 200\nreturn id(p + 100) as i64",
        44,
    );
    run("minus", "", "let p: u8 = 3\nreturn id(p - 4) as i64", 255);
    run(
        "nested",
        "",
        "let n: u64 = 3\nreturn id(id(n + 1) * 2) as i64",
        8,
    );
    let high = "let n: u64 = 18446744073709551615
    if id(n - 1) > 5 { return 1 }
    return 0";
    run("unsigned", "", high, 1);
}

/// Mutant: two typed sides give no type, or the left one gives it.
#[test]
fn two_typed_sides_have_the_type_of_the_language() {
    let of = |n: &str, m: &str, value: &str| {
        format!("let n: {n} = 3\nlet m: {m} = 1\nreturn id({value}) as i64")
    };
    run("u64_u8", "", &of("u64", "u8", "n + m"), 4);
    run("i32_u8", "", &of("i32", "u8", "m + n"), 4);
    run("i64_u64", "", &of("i64", "u64", "n + m"), 4);
    let wide = "let n: u16 = 65535\nlet m: u8 = 45\nreturn id(m + n) as i64";
    run("u8_u16", "", wide, 44);
}

/// Mutant: the count of a shift gives the type, or a comparison has the type of its sides.
#[test]
fn a_shift_a_mask_and_a_comparison_have_their_own_rule() {
    run(
        "shift",
        "",
        "let n: u8 = 200\nreturn id(n << 1) as i64",
        144,
    );
    let count = "let n: u64 = 3\nlet s: u8 = 2\nreturn id(n << s) as i64";
    run("count", "", count, 12);
    run("mask", "", "let n: u8 = 6\nreturn id(n & 3) as i64", 2);
    let compared = "let n: u8 = 3\nif id(n > 2) { return 1 }\nreturn 0";
    run("compared", "", compared, 1);
}

/// Mutant: the gate reads the module without its aliases, or the instance has their names.
#[test]
fn an_alias_is_the_type_that_it_names() {
    let real = "let r: Real = 2.5\nreturn (id(r) * 2.0) as i64";
    run("alias_f64", "type Real = f64;\n", real, 5);
    let small = "let r: Small = 200\nreturn id(r + 100) as i64";
    run("alias_u8", "type Small = u8;\n", small, 44);
    let param = "type Num = i64;\nfn f(r: Num) -> i64 { return id(r) }\n";
    run("alias_param", param, "return f(5)", 5);
}

/// The control: a calculation without a type stays refused by name.
#[test]
fn a_calculation_without_a_type_is_refused_by_name() {
    let src = format!("{ID}fn score() -> i64 {{ let s = \"a\"\nreturn id(s + 1) as i64 }}");
    let needles = ["lower::unresolved_generic"];
    assert_refused("generic_calc_text", &src, &[], &needles);
}

/// The address of a list, a map, a `Vec` or a tuple in an `i64` says nothing of the parts.
///
/// Mutant: such an argument contradicts the type of its parameter.
#[test]
fn a_handle_in_an_i64_goes_to_a_parameter_with_generic_parts() {
    let handle = |stem: &str, generic: &str, call: &str, make: &str, expected: i64| {
        let src = format!(
            "{generic}
fn run(h: i64) -> i64 {{ return {call}(h) }}
fn score() -> i64 {{ {make}
    return run(a as i64) }}"
        );
        assert_both(&format!("generic_handle_{stem}"), &src, &[], expected);
    };
    let list = "let a: array<i64> = [1, 2, 3]";
    let total = "fn total<T>(v: array<T>) -> i64 {
    let mut s: i64 = 0
    for i in 0..v.len() { s = s + (v[i] as i64) }
    return s }";
    handle("list", total, "total", list, 6);
    let first = "fn first<T>(v: array<T>) -> T { return v[0] }";
    handle("first", first, "first", list, 1);
    let size = "fn size<T>(v: Vec<T>) -> i64 { return vec_len(v) }";
    let vec = "let mut a: Vec<i64> = vec_new()
    a = vec_push(a, 4)
    a = vec_push(a, 5)";
    handle("vec", size, "size", vec, 2);
    let of = "fn of<T>(m: map<i64, T>) -> i64 { return map_get(m, 7) as i64 }";
    let map = "let mut a: map<i64, i64> = map_new()
    a = map_insert(a, 7, 42)";
    handle("map", of, "of", map, 42);
    let part = "fn part<T>(p: (T, T)) -> i64 { return p.0 as i64 }";
    handle("tuple", part, "part", "let a: (i64, i64) = (42, 1)", 42);
}
