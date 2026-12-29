// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An index or a value that gives the array name a new array: the read and the store both see
//! the array that the name has when they happen. A submodule of `compound_store_place_run`.

use super::{PRELUDE, row};
use crate::common::project_parity::{assert_both, assert_refused};

/// `mk12` gives a record with arrays of each kind.
const MORE: &str = "fn mk12() -> W {
    return W { p: P { x: 1, y: 2 }, q: Q { xs: [1, 12, 3], k: 0 }, v: V { xs: [1, 12, 3], k: 0 } };
}
";

fn late(stem: &str, rows: &[(&str, String, i64)]) {
    let mut main = format!("{PRELUDE}{MORE}");
    let mut score = String::from("fn score() -> i64 {\n");
    for (at, (name, body, want)) in rows.iter().enumerate() {
        main += &format!("fn {name}() -> i64 {{ let c = C {{ n: 0 }}; {body} }}\n");
        score += &format!("    if {name}() != {want} {{ return {}; }}\n", at + 1);
    }
    assert!(!rows.is_empty() && rows.len() < 100, "{stem}: rows");
    assert_both(stem, &format!("{main}{score}    return 0;\n}}"), &[], 0);
}

/// The store goes into the array that the name has when the store happens. A compound store
/// reads its element before the value runs.
#[test]
fn late_store_sees_the_array_of_its_index_and_value() {
    let s = "let n: i64 = 1; let mut a: array<i64> = [1, 2, 3]; \
             let b: array<i64> = [100, 200, 300];";
    let end = "return a[0] * 1000000 + a[1] * 1000 + a[2];";
    let at = |name, stmt: &str, want| row(name, format!("{s} {stmt} {end}"), want);
    late(
        "late_store",
        &[
            at(
                "plain_index",
                "a[if n == 1 { a = b; 1 } else { 0 }] = 5;",
                100_005_300,
            ),
            at("compound_value", "a[1] += { a = b; 5 };", 100_007_300),
            at("compound_index", "a[{ a = b; 1 }] += 5;", 100_205_300),
        ],
    );
}

#[test]
fn late_fixed_variable_is_read_at_the_store() {
    let s = "let mut a: [i64; 3] = [1, 12, 3]; let b: [i64; 3] = [10, 20, 30];";
    let end = "return a[0] * 1000000 + a[1] * 1000 + a[2];";
    let at = |name, stmt: &str, want| row(name, format!("{s} {stmt} {end}"), want);
    late(
        "late_fixed_variable",
        &[
            at("index", "a[{ a = b; 1 }] += 5;", 10_025_030),
            at("value", "a[1] += { a = b; 5 };", 10_017_030),
            at("plain_index", "a[{ a = b; 1 }] = 5;", 10_005_030),
            at("plain_value", "a[1] = { a = b; 5 };", 10_005_030),
            at(
                "in_a_loop",
                "for i in 0..2 { a[1] += { a = b; 5 }; }",
                10_022_030,
            ),
        ],
    );
}

/// A read of a place fixes the place, runs the index and then reads the element of the place:
/// what the index stored is read, also a new array. An index item of the place is a value of
/// before, and a base that is no place is evaluated first.
#[test]
fn late_read_sees_the_store_of_its_index() {
    let of = |store: &str| format!("if n == 1 {{ {store}; 1 }} else {{ 0 }}");
    let s = "let n: i64 = 1; let mut a: [i64; 3] = [4, 5, 6];";
    let d = "let n: i64 = 1; let mut a: array<i64> = [4, 5, 6]; let b: array<i64> = [10, 20, 30];";
    let i = of("a[1] = 9");
    let at = |name, body: String, want| row(name, format!("{s} {body}"), want);
    late(
        "late_read",
        &[
            at("in_a_let", format!("let r = a[{i}]; return r;"), 9),
            at("sum", format!("return a[{i}] * 10 + a[1];"), 99),
            at("parens", format!("return (a)[{i}];"), 9),
            at("compound", format!("let mut x = 1; x += a[{i}]; return x;"), 10),
            at(
                "two",
                format!("return a[{i}] * 100 + a[{}];", of("a[1] = 7")),
                907,
            ),
            at("left", format!("return a[1] * 100 + a[{i}];"), 509),
            at(
                "whole",
                format!(
                    "let b: [i64; 3] = [10, 20, 30]; return a[{}] * 100 + a[1];",
                    of("a = b")
                ),
                2020,
            ),
            at(
                "arm",
                format!("return a[match n {{ 1 => {{ a[1] = 9; 1 }}, _ => 0 }}];"),
                9,
            ),
            at(
                "in_a_loop",
                "let mut sum = 0; for i in 0..3 { sum = sum * 10 + a[if n == 1 { a[i] = i + 1; i } \
                 else { 0 }]; } return sum;"
                    .to_string(),
                123,
            ),
            row(
                "field",
                format!(
                    "let n: i64 = 1; let w = mk12(); return w.q.xs[1] * 100 + w.q.xs[{}];",
                    of("w.q.xs[1] = 9")
                ),
                1209,
            ),
            row("dyn_element", format!("{d} return a[{i}];"), 9),
            row(
                "dyn_whole",
                format!("{d} return a[{}] * 100 + a[1];", of("a = b")),
                2020,
            ),
            at(
                "new_list",
                format!("return a[{}];", of("a = [6, 7, 8]")),
                7,
            ),
            row(
                "new_record",
                format!(
                    "let n: i64 = 1; let mut w = mk12(); let v = mk12(); let mut y = v.q; \
                     y.xs[1] = 7; return w.q.xs[{}];",
                    of("w = v")
                ),
                7,
            ),
            row(
                "item_of_the_base",
                "let m: array<V> = [V { xs: [1, 2], k: 0 }, V { xs: [3, 4], k: 0 }]; let mut k = 0; \
                 return m[k].xs[if k == 0 { k = 1; 1 } else { 0 }];"
                    .to_string(),
                2,
            ),
            row(
                "call_base",
                "let mut k = 0; let w = mk12(); return of_q(c, w.q)[if k == 0 { k = 1; 1 } else { 0 }] \
                 * 100 + k;"
                    .to_string(),
                1201,
            ),
        ],
    );
}

/// A record that has its type from a pattern, a loop or a value: its fixed array is stored in.
#[test]
fn late_fixed_field_of_a_record_from_a_pattern_is_stored_in() {
    let end = "w.q.xs[t(c, 1)] += 5; return c.n * 1000 + w.q.xs[1];";
    let ws = "let ws: array<W> = [new_w()];";
    late(
        "late_reach",
        &[
            row(
                "each",
                format!(
                    "{ws} for w in ws {{ w.q.xs[t(c, 1)] += 5; }} let w = ws[0]; return c.n * 1000 + w.q.xs[1];"
                ),
                1007,
            ),
            // Each round has its own element: c.n is 11, and both records hold 2 + 5.
            row(
                "each_of_two",
                "let ws: array<W> = [new_w(), new_w()]; for w in ws { w.q.xs[t(c, 1)] += 5; } \
                 let a = ws[0]; let b = ws[1]; return c.n * 10000 + a.q.xs[1] * 100 + b.q.xs[1];"
                    .to_string(),
                110707,
            ),
            row(
                "element",
                format!(
                    "{ws} ws[0].q.xs[t(c, 1)] += 5; let w = ws[0]; return c.n * 1000 + w.q.xs[1];"
                ),
                1007,
            ),
            row(
                "call",
                "let w = tw(c, new_w()); w.q.xs[t(c, 1)] += 5; return c.n * 100 + w.q.xs[1];"
                    .to_string(),
                1107,
            ),
        ],
    );
    // The variable of the loop ends with the loop: a store through it behind the loop has no record.
    let after = format!(
        "{PRELUDE}{MORE}fn score() -> i64 {{ let c = C {{ n: 0 }}; {ws} \
         for w in ws {{ w.q.xs[t(c, 1)] += 5; }} {end} }}"
    );
    assert_refused("late_reach_after", &after, &[], &["E2002"]);
}
