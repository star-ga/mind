// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An array keeps its form: the reads, the loops and the pushes that follow a literal find the
//! record or the value that the literal built. With it: `-x` of a float, a local that has the name
//! of a `const`, and the `print` of a float.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test array_form_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_both_true, assert_build, assert_refused};

/// Mutant: a literal with a computed element gives its name no owner.
#[test]
fn an_element_of_a_literal_of_names_is_read() {
    let src = "fn f(i: i64, n: i64) -> i64 {
    let a = [n, 2]
    return a[i]
}
fn score() -> i64 { return f(0, 5) * 10 + f(1, 5) }";
    assert_both("array_form_names", src, &[], 52);
}

/// Mutant: an array inside of a literal is pushed as a value, or `a[i]` is no record.
#[test]
fn a_row_of_an_array_of_arrays_is_read() {
    let src = "fn f(i: i64) -> i64 {
    let a = [[1, 2], [3, 4]]
    return a[1][i]
}
fn g() -> i64 {
    let a: array<array<i64>> = [[5, 6], [7, 8]]
    let row = a[1]
    return a[0][1] * 10 + row[0]
}
fn score() -> i64 { return f(0) * 100 + g() - 300 }";
    assert_both("array_form_rows", src, &[], 67);
}

/// Mutant: a loop counts a fixed array with the call that counts a record.
#[test]
fn a_loop_reads_each_value_of_a_fixed_array() {
    let src = "fn typed() -> i64 {
    let a: [i64; 3] = [1, 2, 3]
    let mut r: i64 = 0
    for v in a { r = r + v }
    return r
}
fn untyped(k: i64) -> i64 {
    let a = [4, 5]
    let mut r: i64 = 0
    let mut i: i64 = 0
    while i < k {
        for v in a { r = r + v }
        i = i + 1
    }
    return r
}
fn computed(n: i64) -> i64 {
    let a: [i64; 2] = [n, 7]
    let mut r: i64 = 0
    if n > 0 {
        for v in a { r = r * 10 + v }
    }
    return r
}
fn score() -> i64 {
    if typed() == 6 && untyped(2) == 18 && computed(3) == 37 { return 1 }
    return 0
}";
    assert_both_true("array_form_loop", src, &[]);
}

/// Mutant: a block builds `array<T> = []` as a value of a fixed length.
#[test]
fn a_block_builds_a_growable_array() {
    let src = "module q {
    pub fn inner() -> i64 {
        let mut m: array<i64> = []
        m.push(1)
        m.push(2)
        return m.length
    }
}
fn val() -> i64 {
    let mut r: i64 = 0
    region {
        let mut m: array<i64> = []
        m.push(1)
        m.push(2)
        r = m.length
    }
    return r * 10 + inner()
}
fn score() -> i64 { return val() }";
    assert_both("array_form_block", src, &[], 22);
}

/// Mutant: `-x` of a float subtracts from the integer zero, or from `+0.0`.
#[test]
fn a_float_is_negated() {
    let src = "struct P { a: f64 }
fn of(x: f64) -> f64 { return -x }
fn narrow(x: f32) -> f32 { return -x }
fn local() -> i64 {
    let x: f64 = 2.5
    let y: f64 = -x
    return (y * 2.0) as i64
}
fn score() -> i64 {
    let p: P = P { a: 1.5 }
    let z: f64 = 0.0
    let below: i64 = __mind_f64_to_bits(of(z))
    let n: f32 = 4.0 as f32
    if local() == 0 - 5 && (of(p.a) * 2.0) as i64 == 0 - 3 && (narrow(n)) as i64 == 0 - 4
        && below < 0 { return 1 }
    return 0
}";
    assert_both_true("array_form_neg", src, &[]);
}

/// Mutant: a local of a struct type is read as the `const` of its name.
#[test]
fn a_local_hides_the_const_of_its_name() {
    let src = "const table: map<i64, i64> = {1: 10, 2: 20};
struct Table { len: i64, mid: i64 }
fn size(table: Table) -> i64 { table.len }
fn score() -> i64 { return size(Table { len: 5, mid: 6 }) * 10 + table.len() }";
    // The interpreter of `mindc test` holds no map constant: this program runs in a build only.
    assert_build("array_form_shadow", src, &[], 52);
}

/// Mutant: a float operand of `print` goes to the integer print.
#[test]
fn print_of_a_float_is_refused_by_name() {
    let src = "fn score() -> i64 {
    let a: f64 = 1e3
    print(a)
    return 0
}";
    assert_refused("array_form_print", src, &[], &["`print` of this value"]);
    let cast = "fn score() -> i64 {
    let a: f64 = 1e3
    print(a as i64)
    return 4
}";
    assert_both("array_form_print_cast", cast, &[], 4);
}

/// Mutant: any float operand is refused. An integer in a float payload is printed as it is.
#[test]
fn print_of_an_integer_in_a_float_payload_stays() {
    let src = "fn give() -> Option<f64> { return Some(3) }
fn score() -> i64 {
    match give() {
        Some(v) => { let a: f64 = v; print(a); return 4 }
        None => { return 9 }
    }
}";
    assert_both("array_form_print_payload", src, &[], 4);
}
