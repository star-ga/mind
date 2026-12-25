// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record made in a `region { }` may go to a name from outside that no code reads once the
//! region ended. Each way to read the name later keeps `safety::region_escape`: a read after the
//! region, a loop around it, a closure, another name, a write into the record, a call that is
//! given it.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_unread_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "region_leaves/refused_at.rs"]
mod refused_at;
use common::project_parity::assert_both;
use refused_at::assert_leaves_refused;

const DECLS: &str = "struct S { a: [i64; 2], k: i64 }\nstruct W { s: S }\n\
                     fn seen(s: S) -> i64 { return 0 }\n";
/// The name from outside, and an array for numbers that leave.
const OLD: &str =
    "let mut s: S = S { a: [0, 0], k: 3 }\n let out: array<i64> = [0]\n let mut i: i64 = 0\n";
/// The statement that gives the name a record of its region.
const NEW: &str = "s = S { a: [1, 2], k: 5 }";

/// The name of a form, its statements after `OLD` with `@` for `NEW`, and its value.
const STAYS: &[(&str, &str, i64)] = &[
    ("unread", "region { @ }\n return 4", 4),
    (
        "given_in_a_branch",
        "region { if i == 0 { @ } }\n return 4",
        4,
    ),
    ("given_twice", "region { @ }\n region { @ }\n return 4", 4),
    (
        "read_before_the_region",
        "let n: i64 = s.k\n region { @ }\n return n",
        3,
    ),
    (
        "field_read_in_the_region",
        "region { @\n out[0] = s.k }\n return out[0]",
        5,
    ),
    (
        "field_read_in_a_loop_of_the_region",
        "region { @\n for j in 0..2 { out[0] = out[0] + s.k } }\n return out[0]",
        10,
    ),
];

/// The name of a form and its statements after `OLD`: each one is refused.
const REFUSED: &[(&str, &str)] = &[
    ("read_after", "region { @ }\n return s.k"),
    ("element_read_after", "region { @ }\n return s.a[0]"),
    (
        "read_in_a_later_branch",
        "region { @ }\n if i == 0 { return s.k }\n return 4",
    ),
    (
        "read_in_the_next_round",
        "while i < 2 { region { out[0] = out[0] + s.k\n @ }\n i = i + 1 }\n return 4",
    ),
    (
        "read_in_the_next_round_outside",
        "while i < 2 { out[0] = out[0] + s.k\n region { @ }\n i = i + 1 }\n return 4",
    ),
    (
        "read_in_the_region_around",
        "region { region { @ }\n out[0] = s.k }\n return 4",
    ),
    (
        "read_by_a_closure",
        "let g = |s; x: i64| -> i64 { x + s.k }\n region { @ }\n return g(1)",
    ),
    (
        "read_through_another_name",
        "let t: S = s\n region { @ }\n return t.k",
    ),
    (
        "another_name_in_the_region",
        "region { @\n let t: S = s\n out[0] = t.k }\n return 4",
    ),
    ("field_written_after", "region { @ }\n s.k = 1\n return 4"),
    (
        "element_written_after",
        "region { @ }\n s.a[0] = 1\n return 4",
    ),
    (
        "kept_in_a_record",
        "region { @ }\n let w: W = W { s: s }\n return 4",
    ),
    (
        "given_to_a_call_after",
        "region { @ }\n let z: i64 = seen(s)\n return 4",
    ),
    (
        "given_to_a_call_in_the_region",
        "region { @\n let z: i64 = seen(s) }\n return 4",
    ),
];

fn program(body: &str) -> String {
    let body = body.replace('@', NEW);
    format!("{DECLS}fn score() -> i64 {{\n {OLD} {body}\n}}\n")
}

#[test]
fn a_name_that_nothing_reads_after_the_region_takes_its_record() {
    for (name, body, want) in STAYS {
        assert_both(&format!("region_unread_{name}"), &program(body), &[], *want);
    }
}

#[test]
fn a_name_that_may_be_read_after_the_region_stays_refused() {
    for (name, body) in REFUSED {
        let stem = format!("region_unread_{name}");
        assert_leaves_refused(&stem, &program(body), "region {", 0);
    }
}
