// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The order of the parts of a place, and the positions of a statement. A submodule of
//! `compound_store_place_run`.

use super::{DYN, FIX, VS, row, rows};

/// The parts of a place keep the order of the source.
#[test]
fn a_part_of_a_place_reads_what_the_part_before_it_wrote() {
    let two = "return a[0].xs[1] * 100 + a[1].xs[1]";
    let vs = format!("let mut a: array<V> = {VS};");
    let s = format!("let mut s: i64 = 0; {DYN}");
    let sum = "return s * 1000 + a[0] * 100 + a[1];";
    rows(
        "order",
        &[
            row(
                "assigned_first",
                format!("{s} a[{{ s = 1; 0 }} + s] += 5; {sum}"),
                1115,
            ),
            row(
                "assigned_last",
                format!("{s} a[s + {{ s = 1; 0 }}] += 5; {sum}"),
                1610,
            ),
            row(
                "assigned_fixed",
                format!("let mut s: i64 = 0; {FIX} a[{{ s = s + 1; s }}] += 5; {sum}"),
                1115,
            ),
            row(
                "assigned_in_the_value",
                format!("{s} a[t(c, 0) + {{ s = 1; 0 }} + s] += {{ s = 2; s }}; {sum}"),
                2112,
            ),
            row(
                "value_assigns_the_index",
                format!("{s} a[s] += {{ s = 2; 5 }}; {sum}"),
                2610,
            ),
            row(
                "value_assigns_an_index_of_the_receiver",
                format!("let mut i: i64 = 0; {vs} a[i].xs[1] += {{ i = 1; 5 }}; {two};"),
                720,
            ),
            row(
                "part_before_an_assignment",
                format!("let mut i: i64 = 0; {vs} a[i].xs[{{ i = 1; 1 }}] += 5; {two} + i;"),
                721,
            ),
            row(
                "part_before_an_assignment_in_a_fixed_array",
                "let mut i: i64 = 0; \
                 let mut a: array<Q> = [Q { xs: [1, 2, 3], k: 0 }, Q { xs: [10, 20, 30], k: 0 }]; \
                 a[i].xs[{ i = 1; 1 }] += 5; return a[0].xs[1] * 100 + a[1].xs[1] + i;",
                721,
            ),
            row(
                "value_gives_the_name_of_a_nested_record_to_another",
                "let mut w = new_w(); let old = w; w.q.xs[1] += { w = new_w(); w.q.xs[1] = 9; 5 }; \
                 return old.q.xs[1] * 100 + w.q.xs[1];",
                709,
            ),
            row(
                "value_gives_the_name_of_the_record_to_another",
                "let mut q = Q { xs: [1, 2, 3], k: 0 }; let old = q; \
                 q.xs[1] += { q = Q { xs: [7, 8, 9], k: 0 }; 5 }; \
                 return old.xs[1] * 100 + q.xs[1];",
                708,
            ),
            row(
                "value_gives_the_name_of_a_dynamic_record_to_another",
                "let mut v = V { xs: [1, 2, 3], k: 0 }; let old = v; \
                 v.xs[1] += { v = V { xs: [7, 8, 9], k: 0 }; 5 }; \
                 return old.xs[1] * 100 + v.xs[1];",
                708,
            ),
            row(
                "value_assigns_beside_a_deep_place",
                "let mut s: i64 = 0; let w = new_w(); w.q.xs[s] += { s = 2; 5 }; \
                 w.p.x += { s = 3; 5 }; \
                 return w.q.xs[0] * 1000 + w.q.xs[2] * 100 + w.p.x * 10 + s;",
                6363,
            ),
            row(
                "part_before_a_call",
                format!("{vs} a[c.n].xs[t(c, 1)] += 5; {two} + c.n;"),
                721,
            ),
        ],
    );
}

#[test]
fn a_place_runs_once_in_each_position_of_a_statement() {
    let sum = "return c.n * 1000 + a[0] + a[1] + a[2];";
    let v = "let mut v = V { xs: [1, 2, 3], k: 0 };";
    rows(
        "positions",
        &[
            row(
                "in_a_place",
                format!(
                    "{DYN} a[{{ a[t(c, 0)] += 1; a[0] - 1 }}] += 5; return a[0] * 1000 + a[1];"
                ),
                2015,
            ),
            row(
                "in_a_place_of_a_place",
                format!(
                    "{DYN} a[{{ a[{{ a[t(c, 0)] += 1; 1 }}] += 3; a[0] }}] += 5; \
                     return a[0] * 1000000 + a[1] * 1000 + a[2];"
                ),
                2013105,
            ),
            row(
                "in_the_value",
                format!(
                    "{DYN} let mut b: array<i64> = [1, 10, 100]; \
                     a[t(c, 1)] += {{ b[t(c, 2)] += 5; b[2] }}; return c.n * 1000 + a[1];"
                ),
                12115,
            ),
            row(
                "in_a_loop",
                format!(
                    "{DYN} for i in 0..3 {{ a[t(c, i)] += 5; if i < 2 {{ continue; }} \
                     a[t(c, 0)] += 1; }} {sum}"
                ),
                120127,
            ),
            row(
                "fixed_in_a_loop",
                format!("{FIX} for i in 0..3 {{ a[t(c, i)] += 5; }} {sum}"),
                12126,
            ),
            row(
                "fixed_in_a_branch",
                format!("{FIX} if c.n == 0 {{ a[t(c, 1)] += 5; }} {sum}"),
                1116,
            ),
            row(
                "in_an_arm",
                format!(
                    "{DYN} match c.n {{ 0 => {{ a[t(c, 1)] += 5; }} _ => {{ a[0] += 9; }} }} {sum}"
                ),
                1116,
            ),
            row(
                "in_a_region",
                format!("{DYN} region {{ a[t(c, 1)] += 5; }} {sum}"),
                1116,
            ),
            row(
                "in_a_condition",
                format!(
                    "{v} while {{ v.xs[t(c, 1)] += 1; v.xs[1] }} < 5 {{ v.k += 1; }} \
                     return c.n * 1000 + v.xs[1] * 10 + v.k;"
                ),
                111052,
            ),
            row(
                "in_a_guard",
                format!(
                    "{v} let r = match 5 {{ n if {{ v.xs[t(c, 1)] += 1; v.xs[1] }} > 9 => 1, \
                     _ => 2 }}; return c.n * 1000 + v.xs[1] * 10 + r;"
                ),
                1032,
            ),
        ],
    );
}
