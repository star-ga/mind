// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A further name of a tuple made in a `region { }` has the parts of the tuple: a part that is a
//! number may leave the region, a part that may be an allocation of the region is refused with
//! `safety::region_escape`. A name that is given to a call or to a raw store has no such parts.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_part_names_run`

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
use common::project_parity::assert_both_true;
use refused_at::assert_leaves_refused;
use tracks::tracks;

const DECLS: &str = "struct P { x: i64 }
fn seen(t: (i64, i64)) -> i64 { return 0 }
";

/// The names `t`, `u = t` of a tuple of two numbers.
const TWO: &str = "let t: (i64, i64) = (3, 4)\n let u: (i64, i64) = t\n";

/// The name of a form, the statements of its region, the number that `r` holds after it and the
/// number of records that the region frees.
const STAYS: &[(&str, &str, i64, usize)] = &[
    (
        "name_of_a_name",
        "let t: (i64, i64) = (3, 4)\n let u: (i64, i64) = t\n let v: (i64, i64) = u\n r = v.0 * 10 + v.1",
        34,
        1,
    ),
    (
        "name_in_a_branch",
        "let t: (i64, i64) = (3, 4)\n if r > 0 { let u: (i64, i64) = t\n r = u.0 * 10 + u.1 }",
        34,
        1,
    ),
    (
        "name_in_a_loop",
        "let t: (i64, i64) = (3, 4)\n let mut i: i64 = 0\n r = 0\n while i < 2 { let u: (i64, i64) = t\n r = r + u.0 * 10 + u.1\n i = i + 1 }",
        68,
        1,
    ),
    (
        "number_beside_a_record",
        "let t: (P, i64) = (P { x: 7 }, 4)\n let u: (P, i64) = t\n r = u.1 * 10",
        40,
        2,
    ),
    (
        "number_beside_a_text",
        "let t: (String, i64) = (\"ab\", 4)\n let u: (String, i64) = t\n r = u.1",
        4,
        1,
    ),
];

/// The name of a form and the statements of its region after `TWO`: each one is refused.
const REFUSED: &[(&str, &str)] = &[
    // A part that is stored later, by the tuple or by a name of it.
    ("stored_later", "t.0 = __mind_alloc(8)\n r = u.0"),
    (
        "stored_later_under_a_third_name",
        "let v: (i64, i64) = u\n t.1 = __mind_alloc(8)\n r = v.1",
    ),
    (
        "stored_by_a_further_name",
        "u.0 = __mind_alloc(8)\n r = t.0",
    ),
    (
        "stored_in_the_second_round",
        "let mut i: i64 = 0\n while i < 2 { r = u.0\n t.0 = __mind_alloc(8)\n i = i + 1 }",
    ),
    // The name leaves, or gets another tuple.
    ("name_leaves", "w = u"),
    (
        "name_gets_another_tuple",
        "let mut v: (i64, i64) = (1, 2)\n let s: (i64, i64) = (__mind_alloc(8), 4)\n v = s\n r = v.0",
    ),
    (
        "name_of_the_same_spelling",
        "let s: (i64, i64) = (__mind_alloc(8), 4)\n let s: (i64, i64) = s\n r = s.0",
    ),
    // The tuple is given to a call or to a raw store, by one of its names.
    ("given_to_a_call", "let z: i64 = seen(u)\n r = u.0"),
    ("source_given_to_a_call", "let z: i64 = seen(t)\n r = u.0"),
    (
        "raw_store_by_a_further_name",
        "let z: i64 = __mind_store_i64(u, __mind_alloc(8))\n r = u.0",
    ),
    (
        "raw_store_by_the_tuple",
        "let z: i64 = __mind_store_i64(t, __mind_alloc(8))\n r = u.0",
    ),
];

fn program(region: &str, want: i64) -> String {
    format!(
        "{DECLS}fn form() -> i64 {{\n let mut r: i64 = 1\n let mut p: P = P {{ x: 1 }}\n \
         let mut w: (i64, i64) = (0, 0)\n region {{ {region} }}\n return r + w.0 + p.x * 0\n}}\n\
         fn score() -> i64 {{\n if form() == {want} {{ return 1 }}\n return 0\n}}\n"
    )
}

#[test]
fn a_number_leaves_by_a_further_name_of_a_tuple() {
    for (name, region, want, freed) in STAYS {
        let stem = format!("region_part_{name}");
        let main = program(region, *want);
        assert_eq!(tracks(&stem, &main), *freed, "{name}");
        assert_both_true(&stem, &main, &[]);
    }
}

#[test]
fn a_part_of_the_region_stays_refused_under_a_further_name() {
    let record = "let t: (P, i64) = (P { x: 7 }, 4)\n let u: (P, i64) = t\n p = u.0";
    assert_leaves_refused("region_part_record", &program(record, 7), "region {", 7);
    for (name, rest) in REFUSED {
        let region = format!("{TWO} {rest}");
        let stem = format!("region_part_{name}");
        assert_leaves_refused(&stem, &program(&region, 0), "region {", 0);
    }
}
