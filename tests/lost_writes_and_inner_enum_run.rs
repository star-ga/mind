// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Writes that were lost, a cast that lost its sign, and an `enum` inside a function.
//!
//! Each program gave a wrong value or stopped the compiler. An inner `enum` that code names is
//! refused by name (`E2330`).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test lost_writes_and_inner_enum_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused};

/// Mutant caught: the body is not written after the guard again, so it reads the old `k`.
#[test]
fn an_arm_reads_what_its_guard_assigned_to_a_bound_name() {
    assert_both(
        "lost_guard",
        "fn score() -> i64 {
    let o: Option<i64> = Some(5);
    let v: i64 = match o { Some(k) if { k = k + 1; k } == 6 => k, _ => 0, };
    return v;
}
",
        &[],
        6,
    );
}

/// Mutant caught: a guard with an outer assignment runs two times in place of the refusal.
#[test]
fn a_guard_with_a_second_effect_is_still_refused() {
    assert_refused(
        "lost_guard_outer",
        "fn score() -> i64 {
    let mut s: i64 = 0;
    let o: Option<i64> = Some(5);
    let v: i64 = match o { Some(k) if { k = k + 1; s = s + 1; k } == 6 => k, _ => 0, };
    return v + s;
}
fn main() -> i64 { return score(); }
",
        &[],
        &["E2320"],
    );
}

/// Mutant caught: only a store in a local array takes the branch form.
#[test]
fn a_store_in_an_outer_array_leaves_a_block() {
    assert_both(
        "lost_block_store",
        "fn note(x: i64) -> i64 { return x; }
fn score() -> i64 {
    let mut a: [i64; 2] = [1, 2];
    { if a[0] == 1 { a[0] = 5; } note(3); }
    return a[0];
}
",
        &[],
        5,
    );
}

/// Mutant caught: the bare assignment of a lone catch-all arm is lowered as an expression.
#[test]
fn a_lone_catch_all_arm_may_be_an_assignment() {
    assert_both(
        "lost_lone_arm",
        "fn score() -> i64 {
    let mut y: i64 = 1;
    let mut z: i64 = 1;
    let x: i64 = 3;
    match x { _ => y = 5, }
    match x { n => z = n, }
    return y * 10 + z;
}
",
        &[],
        53,
    );
}

/// Mutant caught: the cast that marks the value unsigned is taken off before the value runs.
#[test]
fn a_cast_of_a_branch_value_stays_unsigned() {
    assert_both(
        "lost_unsigned_cast",
        "fn pick(c: i64, a: u64, b: u64) -> i64 {
    let f: f64 = (if c > 0 { a } else { b }) as f64;
    if f > 1.0 { return 12; }
    return 3;
}
fn score() -> i64 {
    let a: u64 = 9223372036854775808;
    let b: u64 = 7;
    return pick(1, a, b);
}
",
        &[],
        12,
    );
}

/// Mutant caught: an inner `enum` that code names reaches the lowering.
#[test]
fn an_inner_enum_that_is_used_is_refused() {
    assert_refused(
        "lost_inner_enum",
        "fn a() -> i64 { enum E { A, B } match E.B { E.A => 1, E.B => 2 } }
fn b() -> i64 { enum E { B, A } match E.B { E.A => 1, E.B => 2 } }
fn main() -> i64 { return a() * 10 + b(); }
",
        &[],
        &["E2330"],
    );
}

/// Mutant caught: each inner `enum` is refused, also one that changes nothing.
#[test]
fn an_inner_enum_that_changes_nothing_stays() {
    assert_both(
        "lost_inner_enum_unused",
        "enum T { A, B }
fn score() -> i64 {
    enum E { A, B }
    enum T { A, B }
    let t = T::B;
    match t { T::A => 1, T::B => 2 }
}
",
        &[],
        2,
    );
}

/// Mutant caught: the second `enum` of one name is refused before its use is looked at.
#[test]
fn an_inner_enum_like_the_one_of_the_file_stays() {
    assert_both(
        "lost_inner_enum_same",
        "enum E { A, B }
fn five() -> i64 {
    enum E { A, B }
    return 5;
}
fn score() -> i64 {
    let e = E::B;
    match e { E::A => 1, E::B => five() }
}
",
        &[],
        5,
    );
}
