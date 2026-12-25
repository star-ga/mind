// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The order of a plain store, of a read and of a stop, and the array that has no name. A
//! submodule of `compound_store_place_run`.

use super::{DYN, FIX, PRELUDE, VS, row, rows};
use crate::common::project_parity::{
    Outcome, assert_refused, build_outcome, can_build, eval_outcome,
};

#[test]
fn a_plain_store_runs_its_receiver_then_its_index_then_its_value() {
    let vs = format!("let mut a: array<V> = {VS}; let mut i: i64 = 0;");
    let two = "return a[0].xs[1] * 100 + a[1].xs[1] + i;";
    rows(
        "plain",
        &[
            row(
                "fixed",
                format!("{FIX} a[t(c, 1)] = t(c, 2); return c.n * 1000 + a[1];"),
                12002,
            ),
            row(
                "dynamic",
                format!("{DYN} a[t(c, 1)] = t(c, 2); return c.n * 1000 + a[1];"),
                12002,
            ),
            row(
                "field_element",
                "let q = Q { xs: [1, 2, 3], k: 0 }; tq(c, q).xs[t(c, 2)] = t(c, 3); \
                 return c.n * 1000 + q.xs[2];",
                123003,
            ),
            row(
                "receiver_index_first",
                format!("{vs} a[i].xs[{{ i = 1; 1 }}] = 5; {two}"),
                521,
            ),
            row(
                "receiver_index_before_the_value",
                format!("{vs} a[i].xs[1] = {{ i = 1; 5 }}; {two}"),
                521,
            ),
            row(
                "read",
                format!("{FIX} let x = a[t(c, 1)]; return c.n * 1000 + x;"),
                1010,
            ),
            row(
                "swap",
                format!(
                    "{DYN} let x = a[t(c, 0)]; a[t(c, 0)] = a[t(c, 1)]; a[t(c, 1)] = x; \
                     return c.n * 1000 + a[0] * 10 + a[1];"
                ),
                11101,
            ),
            row(
                "written_twice",
                format!("{FIX} a[t(c, 1)] = a[t(c, 1)] + 5; return c.n * 1000 + a[1];"),
                11015,
            ),
            row(
                "value_changes_another_element",
                "let mut q = Q { xs: [1, 2, 3], k: 0 }; q.xs[0] = up_q(q); \
                 return q.xs[0] * 100 + q.xs[1] * 10 + q.xs[2];",
                593,
            ),
            row(
                "value_replaces_the_array",
                "let mut v = V { xs: [1, 2, 3], k: 0 }; let old: array<i64> = v.xs; \
                 v.xs[0] = up_v(v); return old[0] * 10 + v.xs[0];",
                57,
            ),
        ],
    );
}

/// A stop comes at its point in the order: the read of the place, the value, then the store.
#[test]
fn a_stop_in_a_store_comes_at_its_point_in_the_order() {
    for (name, stmt, status) in [
        ("read_before_value", "a[t(c, 5)] += 1 / z;", 77),
        ("value_before_store", "a[t(c, 5)] = 1 / z;", 79),
        ("index_before_value", "a[1 / z] = a[t(c, 5)];", 79),
    ] {
        let main = format!(
            "{PRELUDE}fn score() -> i64 {{ let c = C {{ n: 0 }}; {FIX} let z: i64 = c.n; {stmt} \
             return a[0]; }}"
        );
        if !can_build() {
            return;
        }
        let Outcome::Score(got) = build_outcome(name, &main, &[]) else {
            panic!("{name}: the build gives an image");
        };
        assert_eq!(got, status, "{name}: exit status");
    }
}

/// A store in the array that a call gives: a dynamic array is the one of the caller. A fixed one
/// is a value that nobody can read again, so the store is refused and not lost, in a function,
/// a branch and a loop.
#[test]
fn a_store_in_the_array_of_a_call_is_seen_or_refused() {
    rows(
        "array_of_a_call",
        &[row(
            "dynamic",
            "let v = V { xs: [1, 10, 100], k: 0 }; of_v(t(c, 1), v)[t(c, 2)] += 5; \
             return c.n * 1000 + v.xs[2];",
            12105,
        )],
    );
    let fixed = [
        ("call", "of_q(c, q)[1] += 5;"),
        ("then", "if c.n == 0 { of_q(c, q)[1] += 5; }"),
        ("else", "if c.n == 1 { } else { of_q(c, q)[1] += 5; }"),
        ("while", "while c.n == 0 { of_q(c, q)[1] += 5; }"),
    ];
    for (name, stmt) in fixed {
        let main = format!(
            "{PRELUDE}fn score() -> i64 {{ let c = C {{ n: 0 }}; \
             let q = Q {{ xs: [1, 2, 3], k: 0 }}; {stmt} return q.xs[1]; }}"
        );
        assert_refused(name, &main, &[], &["E6009", "store in a fixed array"]);
        let Outcome::Refused(log) = eval_outcome(name, &main, &[]) else {
            panic!("{name}: mindc test must refuse the store");
        };
        let reason = "must be a simple array variable";
        assert!(log.contains(reason), "{name}: mindc test names it\n{log}");
    }
}

/// The name of a part hides no written name.
#[test]
fn a_written_name_keeps_its_value() {
    let named = |name: &str| {
        format!("{DYN} let {name}: i64 = 2; a[t(c, 1)] += {name}; return a[1] * 10 + {name};")
    };
    let array = "let mut __mind_operand_place_0: [i64; 3] = [1, 10, 100]; \
                 __mind_operand_place_0[t(c, 1)] += 5; return __mind_operand_place_0[1];";
    rows(
        "written_names",
        &[
            row("first", named("__mind_operand_place_0"), 122),
            row("second", named("__mind_operand_place_1"), 122),
            row("array", array, 15),
        ],
    );
}
