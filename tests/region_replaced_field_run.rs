// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A field of a record of a `region { }` that a record from outside replaces holds that record
//! from then on, so it may leave. That is so for one store of this field, in the region's own
//! statements, into a record literal that has no other name. Each other form is refused with
//! `safety::region_escape`.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_replaced_field_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "region_leaves/refused_at.rs"]
mod refused_at;
#[path = "region_leaves/tracks.rs"]
mod tracks;
use common::project_parity::{assert_both_true, assert_build};
use refused_at::assert_leaves_refused;
use tracks::tracks;

const DECLS: &str = "struct P { x: i64 }
struct Two { p: P, n: i64 }
struct Pair { a: P, b: P }
struct Wrap { t: Two }
fn put(o: Two, p: P) -> i64 { o.p = p  return 0 }
";

/// The record `o` of the region, with a record of the region in `o.p`.
const MADE: &str = "let o: Two = Two { p: P { x: 7 }, n: 0 }\n";

/// The name of a form, the statements after `MADE`, the number that the function returns
/// (`p.x * 10 + r`) and the number of records that the region frees.
const STAYS: &[(&str, &str, i64, usize)] = &[
    ("replaced", "o.p = old\n p = o.p", 51, 2),
    (
        "read_in_a_loop",
        "o.p = old\n let mut i: i64 = 0\n while i < 2 { p = o.p\n i = i + 1 }",
        51,
        2,
    ),
    (
        "read_in_a_branch",
        "o.p = old\n if c > 0 { p = o.p }",
        51,
        2,
    ),
    (
        "number_of_the_older_record",
        "o.p = old\n o.p.x = 9\n p = o.p",
        91,
        2,
    ),
    (
        "one_of_two_fields",
        "let w: Pair = Pair { a: P { x: 3 }, b: P { x: 4 } }\n w.a = old\n p = w.a",
        51,
        5,
    ),
];

/// The name of a form and the statements after `MADE`: each one is refused.
const REFUSED: &[(&str, &str)] = &[
    // The field may still hold the record of the region when it is read.
    ("replaced_in_one_branch", "if c > 5 { o.p = old }\n p = o.p"),
    (
        "replaced_in_a_block_of_a_loop",
        "let mut i: i64 = 0\n while i < 0 { o.p = old\n i = i + 1 }\n p = o.p",
    ),
    ("read_before_the_store", "p = o.p\n o.p = old"),
    (
        "read_in_a_loop_before_the_store",
        "let mut i: i64 = 0\n while i < 2 { p = o.p\n i = i + 1 }\n o.p = old",
    ),
    ("stored_again", "o.p = old\n o.p = P { x: 9 }\n p = o.p"),
    (
        "stored_again_in_a_loop",
        "o.p = old\n let mut i: i64 = 0\n while i < 2 { p = o.p\n o.p = P { x: 9 }\n i = i + 1 }",
    ),
    (
        "replaced_by_a_record_of_the_region",
        "let q: P = P { x: 9 }\n o.p = q\n p = o.p",
    ),
    (
        "replaced_by_a_name_of_the_region",
        "let a: P = old\n o.p = a\n p = o.p",
    ),
    (
        "other_field_is_of_the_region",
        "let w: Pair = Pair { a: P { x: 3 }, b: P { x: 4 } }\n w.a = old\n p = w.b",
    ),
    // The record has another name, or is given away.
    (
        "replaced_by_another_name",
        "let a: Two = o\n a.p = old\n p = o.p",
    ),
    (
        "stored_by_another_name",
        "let a: Two = o\n o.p = old\n a.p = P { x: 9 }\n p = o.p",
    ),
    (
        "stored_in_a_called_function",
        "o.p = old\n let k: i64 = put(o, P { x: 9 })\n p = o.p",
    ),
    (
        "record_in_a_record",
        "let w: Wrap = Wrap { t: o }\n w.t.p = old\n p = w.t.p",
    ),
    ("record_leaves", "o.p = old\n s = o"),
    (
        "raw_store_of_the_record",
        "o.p = old\n let k: i64 = __mind_store_i64(o, __mind_alloc(8))\n p = o.p",
    ),
    // A store through the field writes into the older record.
    (
        "stored_through_the_field",
        "o.p = old\n let q: Pair = Pair { a: old, b: old }\n o.p.x = __mind_alloc(8)\n p = o.p\n s = q.a",
    ),
];

fn program(region: &str, want: i64) -> String {
    format!(
        "{DECLS}fn form() -> i64 {{\n let c: i64 = 1\n let old: P = P {{ x: 5 }}\n \
         let mut p: P = P {{ x: 1 }}\n let mut r: i64 = 1\n \
         let mut s: Two = Two {{ p: old, n: 0 }}\n region {{ {region} }}\n \
         return p.x * 10 + r + s.n\n}}\n\
         fn score() -> i64 {{\n if form() == {want} {{ return 1 }}\n return 0\n}}\n"
    )
}

#[test]
fn a_replaced_field_holds_the_older_record() {
    for (name, rest, want, freed) in STAYS {
        let stem = format!("region_field_{name}");
        let main = program(&format!("{MADE} {rest}"), *want);
        assert_eq!(tracks(&stem, &main), *freed, "{name}");
        assert_both_true(&stem, &main, &[]);
    }
    // The field as the value of the region.
    let main = "struct P { x: i64 }\nstruct Two { p: P, n: i64 }\nfn score() -> i64 {\n \
                let old: P = P { x: 5 }\n \
                let p: P = region { let o: Two = Two { p: P { x: 7 }, n: 0 }\n o.p = old\n o.p }\n \
                if p.x == 5 { return 1 }\n return 0\n}\n";
    assert_both_true("region_field_as_the_value", main, &[]);
}

/// Raw stores beside a replaced field that leave nothing of the region for a later read.
#[test]
fn a_raw_store_beside_a_replaced_field_is_kept() {
    let rows = [
        (
            "address_that_nothing_reads",
            "o.p = old\n let k: i64 = __mind_store_i64(o.p, __mind_alloc(8))",
            11,
        ),
        (
            "number_through_the_field",
            "o.p = old\n let k: i64 = __mind_store_i64(o.p, 9)\n p = o.p",
            91,
        ),
        (
            "address_into_memory_of_the_region",
            "o.p = old\n let a: i64 = __mind_alloc(8)\n let k: i64 = __mind_store_i64(a, __mind_alloc(8))\n p = o.p",
            51,
        ),
    ];
    for (name, rest, want) in rows {
        let main = program(&format!("{MADE} {rest}"), want);
        assert_build(&format!("region_field_{name}"), &main, &[], 1);
    }
}

#[test]
fn a_field_that_may_hold_a_record_of_the_region_stays_refused() {
    for (name, rest) in REFUSED {
        let region = format!("{MADE} {rest}");
        let stem = format!("region_field_{name}");
        assert_leaves_refused(&stem, &program(&region, 0), "region {", 0);
    }
    // The older record is one of the region around: that region refuses it.
    let main = "struct P { x: i64 }\nstruct Two { p: P, n: i64 }\nfn score() -> i64 {\n \
                let mut p: P = P { x: 1 }\n region { let a: P = P { x: 7 }\n \
                region { let o: Two = Two { p: P { x: 2 }, n: 0 }\n o.p = a\n p = o.p } }\n \
                return p.x\n}\n";
    assert_leaves_refused(
        "region_field_of_the_region_around",
        main,
        "region { let a",
        7,
    );
}
