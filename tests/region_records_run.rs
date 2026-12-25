// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record that leaves its `region` is refused with `safety::region_escape`, or the region does
//! not free it.
//!
//! The number of `__mind_region_track` calls says how many records a region frees.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_records_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "region_leaves/refused_at.rs"]
mod refused_at;
#[path = "region_leaves/rows.rs"]
mod rows;
#[path = "region_leaves/tracks.rs"]
mod tracks;
use common::project_parity::{assert_build, unused_names};
use refused_at::assert_leaves_refused;
use rows::{KEPT, REFUSED};
use tracks::tracks;

const DECLS: &str = "struct P { x: i64 }
struct Two { p: P, n: i64 }
struct Small { s: i32, b: bool }
enum E { A(i64), B }
fn same(p: P) -> P { return p }
fn put(o: Two, p: P) -> i64 { o.p = p  return 0 }
fn both(o: Two) -> i64 { return o.p.x * 10 + o.n }
fn num(e: E) -> i64 { return match e { E::A(n) => n, E::B => 0, } }
fn fill() -> i64 { let mut i: i64 = 0
 let mut s: i64 = 0
 while i < 100 { let p: P = P { x: 9999 }
 let q: (i64, i64) = (7777, 7777)
 let w: Two = Two { p: p, n: 8888 }
 s = s + p.x + q.0 + w.n
 i = i + 1 }
 return s - s }
";

/// The functions with a region that only some forms call: each one is refused by itself.
const HELPERS: &[(&str, &str)] = &[
    ("made(", "fn made() -> P { region { P { x: 7 } } }\n"),
    (
        "given(",
        "fn given() -> P { return region { P { x: 7 } } }\n",
    ),
    (
        "early(",
        "fn early(c: i64) -> P { region { let p: P = P { x: 7 }\n if c > 0 { return p } }\n return P { x: 1 } }\n",
    ),
];

/// The name of a form, its statements and the number that they return.
type Form = (&'static str, &'static str, i64);

/// Only numbers leave: the region frees as many records as the last number says.
const STAYS: &[(Form, usize)] = &[
    (
        (
            "number",
            "let mut r: i64 = 1\n region { let p: P = P { x: 7 }\n r = p.x }\n let z: i64 = fill()\n return r + z",
            7,
        ),
        1,
    ),
    (
        (
            "value_of_the_region",
            "let r: i64 = region { let p: P = P { x: 7 }\n p.x + 1 }\n return r",
            8,
        ),
        1,
    ),
    (
        (
            "record_in_a_record",
            "let mut r: i64 = 1\n region { let o: Two = Two { p: P { x: 7 }, n: 2 }\n r = o.p.x * 10 + o.n }\n return r",
            72,
        ),
        2,
    ),
    (
        (
            "field_of_the_region",
            "let mut r: i64 = 1\n region { let o: Two = Two { p: P { x: 1 }, n: 2 }\n o.p = P { x: 6 }\n o.n = 3\n r = o.p.x * 10 + o.n }\n return r",
            63,
        ),
        3,
    ),
    (
        (
            "tuple_and_name",
            "let mut r: i64 = 1\n region { let t: (i64, i64) = (3, 4)\n let u: (i64, i64) = t\n r = u.0 * 10 + u.1 }\n return r",
            34,
        ),
        1,
    ),
    (
        (
            "older_record",
            "let mut o: P = P { x: 1 }\n region { let p: P = P { x: 7 }\n o.x = p.x }\n return o.x",
            7,
        ),
        1,
    ),
    (
        (
            "branch",
            "let mut r: i64 = 1\n region { let p: P = P { x: 7 }\n if p.x > 5 { r = p.x } else { r = 2 } }\n return r",
            7,
        ),
        1,
    ),
    (
        (
            "loop",
            "let mut r: i64 = 0\n region { let p: P = P { x: 7 }\n let mut i: i64 = 0\n while i < p.x { r = r + p.x\n i = i + 1\n if i == 3 { break } } }\n return r",
            21,
        ),
        1,
    ),
    (
        (
            "loop_of_regions",
            "let mut r: i64 = 0\n for i in 0..3 { region { let p: P = P { x: i }\n r = r + p.x + 1 } }\n return r",
            6,
        ),
        1,
    ),
    (
        (
            "break",
            "let mut i: i64 = 0\n while i < 9 { region { let q: P = P { x: i }\n if q.x == 3 { break } }\n i = i + 1 }\n return i",
            3,
        ),
        1,
    ),
    (
        (
            "continue",
            "let mut i: i64 = 0\n let mut r: i64 = 0\n while i < 9 { i = i + 1\n region { let q: P = P { x: i }\n if q.x == 3 { continue }\n r = r + q.x } }\n return r",
            42,
        ),
        1,
    ),
    (
        (
            "field_that_is_replaced",
            "let old: P = P { x: 5 }\n let mut p: P = P { x: 1 }\n region { let o: Two = Two { p: P { x: 7 }, n: 0 }\n o.p = old\n p = o.p }\n let z: i64 = fill()\n return p.x + z",
            5,
        ),
        2,
    ),
    (
        (
            "compared",
            "let mut r: i64 = 0\n region { let a: i64 = __mind_alloc(8)\n if a > 0 { r = 7 } }\n return r",
            7,
        ),
        1,
    ),
    (
        (
            "small_fields",
            "let mut r: i64 = 1\n region { let w: Small = Small { s: 6, b: true }\n if w.b { r = r + w.s } }\n return r",
            7,
        ),
        1,
    ),
];

fn program(body: &str, want: i64) -> String {
    let names = unused_names();
    let helpers: String = HELPERS
        .iter()
        .filter(|(call, _)| body.contains(&format!(" {call}")))
        .map(|(_, text)| *text)
        .collect();
    format!(
        "{DECLS}{helpers}fn form() -> i64 {{\n{names} {body}\n}}\nfn score() -> i64 {{\n \
         if form() == {want} {{ return 1 }}\n return 0\n}}\n"
    )
}

#[test]
fn a_record_that_leaves_its_region_is_refused() {
    for ((name, body, wanted), marker) in REFUSED {
        let stem = format!("region_leaves_{name}");
        assert_leaves_refused(&stem, &program(body, *wanted), marker, *wanted);
    }
}

#[test]
fn a_record_that_leaves_by_a_return_is_refused() {
    // The outer region ends after a region of `early` that a `return` left.
    let body = "let mut p: P = P { x: 1 }\n region { p = early(1) }\n return p.x";
    let main = program(body, 7);
    assert_leaves_refused("region_leaves_return", &main, "fn early(", 7);
}

/// The control of the count is here too: each of these regions gives no record to the runtime.
#[test]
fn a_record_that_leaves_and_is_not_freed_keeps_its_value() {
    for (name, body, want) in KEPT {
        let source = program(body, *want);
        assert_eq!(tracks(name, &source), 0, "{name}");
        assert_build(&format!("region_leaves_{name}"), &source, &[], 1);
    }
}

#[test]
fn a_region_with_no_record_that_leaves_frees_each_one() {
    for ((name, body, want), freed) in STAYS {
        let source = program(body, *want);
        assert_eq!(tracks(name, &source), *freed, "{name}");
        assert_build(&format!("region_stays_{name}"), &source, &[], 1);
    }
}

#[test]
fn a_region_with_a_record_that_leaves_by_a_name_is_refused() {
    let body = "let mut p: P = P { x: 1 }\n let mut r: i64 = 0\n region { let q: P = P { x: 7 }\n let o: Two = Two { p: P { x: 2 }, n: 0 }\n p = q }\n return p.x + r";
    let main = program(body, 7);
    assert_leaves_refused("region_leaves_by_a_name", &main, "region { let q: P", 7);
}

/// One of the numbers behind the region was the name of the call that tracks the record too.
#[test]
fn the_call_that_tracks_a_record_takes_no_number_of_the_function() {
    let adds = " s = s + 1\n".repeat(100);
    let main = format!(
        "struct P {{ x: i64 }}\nfn score() -> i64 {{\n let mut s: i64 = 0\n \
         region {{ let p: P = P {{ x: 7 }}\n s = s + p.x }}\n{adds} return s\n}}\n"
    );
    assert_build("region_track_name", &main, &[], 107);
}
