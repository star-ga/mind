// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each way out of a `region`, for a record, a string, an array and a map that the region makes.
//!
//! A record, an array or a map that leaves is refused with `safety::region_escape`, where the rows
//! name a place; a string that leaves is in no region. `fill()` makes values of the same sizes after
//! the region, so a value that did not stay does not keep its bytes. Each form that is built gives 7,
//! and 7 is what a refused one gives once it is lowered. `region_records_run` holds what stays.
//! An insert in a map is no row here: the lowering of `m.insert(k, v)` has tests of its own.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_ways_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "region_leaves/refused_at.rs"]
mod refused_at;
use common::project_parity::{assert_build, assert_refused, unused_names};
use refused_at::assert_leaves_refused;

/// The name of a kind, its type `$T`, an older value `$OLD`, the one that the region makes `$NEW`,
/// and the code that returns the number 7 from `v`.
type Kind = (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
);

/// The array and the map hold records.
const KINDS: &[Kind] = &[
    ("record", "P", "P { x: 1 }", "P { x: 7 }", "return v.x"),
    (
        "string",
        "string",
        "\"a\"",
        "string_push_str(\"ab\", \"cdefg\")",
        "return string_len(v)",
    ),
    (
        "array",
        "array<P>",
        "[P { x: 1 }]",
        "[P { x: 3 }, P { x: 4 }]",
        "let a: P = v.get(0)\n let b: P = v.get(1)\n return a.x + b.x",
    ),
    (
        "map",
        "map<i64, P>",
        "{1: P { x: 1 }}",
        "{1: P { x: 3 }, 2: P { x: 4 }}",
        "let a: P = v.get(1)\n let b: P = v.get(2)\n return a.x + b.x",
    ),
];

const DECLS: &str = "struct P { x: i64 }
struct H { v: $T, n: i64 }
struct G { h: H }
fn rd(v: $T) -> i64 { $READ }
fn put(o: H, v: $T) -> i64 { o.v = v  return 0 }
fn fill() -> i64 { let mut i: i64 = 0
 let mut s: i64 = 0
 while i < 100 { let a: P = P { x: 9999 }
 let b: (i64, i64) = (7777, 7777)
 let c: (i64, i64, i64) = (7777, 7777, 7777)
 let d: (i64, i64, i64, i64) = (7777, 7777, 7777, 7777)
 s = s + a.x + b.0 + c.0 + d.0
 i = i + 1 }
 return s - s }
";

/// The functions with a region that only some ways call: each one is refused by itself.
const HELPERS: &[(&str, &str)] = &[
    (
        "fresh(",
        "fn fresh(o: H) -> i64 { region { o.v = $NEW }\n return 0 }\n",
    ),
    (
        "early(",
        "fn early(c: i64) -> $T { region { let v: $T = $NEW\n if c > 0 { return v } }\n return $OLD }\n",
    ),
];

/// A way, its statements, and the text of the line where a record, an array or a map leaves.
/// `None`: no kind is refused.
type Way = (&'static str, &'static str, Option<&'static str>);

/// The value leaves its region, and the code after it reads 7.
const WAYS: &[Way] = &[
    (
        "assignment",
        "let mut v: $T = $OLD\n region { v = $NEW }\n let z: i64 = fill()\n return rd(v) + z",
        Some("region { v = $NEW }"),
    ),
    (
        "field",
        "let mut o: H = H { v: $OLD, n: 0 }\n region { o.v = $NEW }\n let z: i64 = fill()\n return rd(o.v) + z",
        Some("region { o.v = $NEW }"),
    ),
    (
        "push",
        "let mut a: array<$T> = []\n region { a.push($NEW) }\n let z: i64 = fill()\n let v: $T = a.get(0)\n return rd(v) + z",
        None,
    ),
    (
        "value",
        "let v: $T = region { $NEW }\n let z: i64 = fill()\n return rd(v) + z",
        Some("= region { $NEW }"),
    ),
    (
        "return",
        "let mut v: $T = $OLD\n region { v = early(1) }\n let z: i64 = fill()\n return rd(v) + z",
        Some("fn early("),
    ),
    (
        "break",
        "let mut v: $T = $OLD\n region { let mut i: i64 = 0\n while i < 3 { i = i + 1\n region { v = $NEW\n if i == 2 { break } } } }\n let z: i64 = fill()\n return rd(v) + z",
        Some("region { let mut i: i64 = 0"),
    ),
    (
        "call",
        "let mut o: H = H { v: $OLD, n: 0 }\n region { let k: i64 = put(o, $NEW) }\n let z: i64 = fill()\n return rd(o.v) + z",
        None,
    ),
    (
        "captured_after_an_assignment",
        "let mut v: $T = $OLD\n region { v = $NEW }\n let f = |v; k: i64| -> i64 { rd(v) + k }\n let z: i64 = fill()\n return f(z)",
        Some("region { v = $NEW }"),
    ),
    (
        "captured_value",
        "let v: $T = region { $NEW }\n let f = |v; k: i64| -> i64 { rd(v) + k }\n let z: i64 = fill()\n return f(z)",
        Some("= region { $NEW }"),
    ),
];

/// More ways of a record.
const RECORD_WAYS: &[Way] = &[
    (
        "element",
        "let mut a: array<$T> = [$OLD]\n region { a[0] = $NEW }\n let z: i64 = fill()\n let v: $T = a.get(0)\n return rd(v) + z",
        Some("region { a[0] = $NEW }"),
    ),
    (
        "field_of_a_field",
        "let mut g: G = G { h: H { v: $OLD, n: 0 } }\n region { g.h.v = $NEW }\n let z: i64 = fill()\n return rd(g.h.v) + z",
        Some("region { g.h.v = $NEW }"),
    ),
    (
        "field_of_a_parameter",
        "let mut o: H = H { v: $OLD, n: 0 }\n let k: i64 = fresh(o)\n let z: i64 = fill()\n return rd(o.v) + z",
        Some("fn fresh("),
    ),
    (
        "inner_region",
        "let mut r: i64 = 0\n region { let mut v: $T = $OLD\n region { v = $NEW }\n let z: i64 = fill()\n r = rd(v) + z }\n return r",
        Some("region { v = $NEW }"),
    ),
    (
        "last_round_of_a_loop",
        "let mut v: $T = $OLD\n for i in 0..3 { region { v = $NEW } }\n let z: i64 = fill()\n return rd(v) + z",
        Some("region { v = $NEW }"),
    ),
    (
        "record_of_a_string",
        "let mut s: String = \"a\"\n region { let b: String = \"abcdefg\"\n s = String { addr: string_addr(b), len: string_len(b), cap: 0 } }\n let z: i64 = fill()\n return string_len(s) + z",
        Some("region { let b: String"),
    ),
];

/// A closure stands only in a `let` of the function itself, not of a region: the code of the
/// refusal, and the way.
const REFUSED: &[(&str, (&str, &str))] = &[
    (
        "error[closure][E2600]",
        (
            "closure_of_the_region",
            "let mut r: i64 = 0\n region { let v: $T = $NEW\n let f = |v; k: i64| -> i64 { rd(v) + k }\n r = f(0) }\n return r",
        ),
    ),
    (
        "error[parse][E1001]",
        (
            "closure_that_leaves",
            "let f = region { let v: $T = $NEW\n |v; k: i64| -> i64 { rd(v) + k } }\n let z: i64 = fill()\n return f(0) + z",
        ),
    ),
];

/// Every way in every kind: its stem, its program and its kind.
fn each(ways: &[(&str, &str)], kinds: &[Kind], mut run: impl FnMut(&str, &str, &str, usize)) {
    let names = unused_names();
    for (row, (way, body)) in ways.iter().enumerate() {
        for (kind, ty, old, new, read) in kinds {
            let helpers: String = HELPERS
                .iter()
                .filter(|(call, _)| body.contains(&format!(" {call}")))
                .map(|(_, text)| *text)
                .collect();
            let text = format!("{DECLS}{helpers}fn score() -> i64 {{\n{names} {body}\n}}\n");
            run(
                &format!("region_way_{way}_{kind}"),
                &filled(&text, (*ty, *old, *new, *read)),
                kind,
                row,
            );
        }
    }
}

fn filled(text: &str, (ty, old, new, read): (&str, &str, &str, &str)) -> String {
    let text = text.replace("$READ", read).replace("$T", ty);
    text.replace("$OLD", old).replace("$NEW", new)
}

/// A string is made by a call, so its bytes are in no region: each way keeps it.
fn leaves(ways: &[Way], kinds: &[Kind]) {
    let pairs: Vec<(&str, &str)> = ways.iter().map(|(way, body, _)| (*way, *body)).collect();
    each(&pairs, kinds, |stem, main, kind, row| match ways[row].2 {
        Some(marker) if kind != "string" => {
            let found = kinds.iter().find(|k| k.0 == kind).expect("the kind");
            let marker = filled(marker, (found.1, found.2, found.3, found.4));
            assert_leaves_refused(stem, main, &marker, 7);
        }
        _ => assert_build(stem, main, &[], 7),
    });
}

#[test]
fn a_value_that_leaves_its_region_is_refused_or_kept() {
    leaves(WAYS, KINDS);
    leaves(RECORD_WAYS, &KINDS[..1]);
}

#[test]
fn a_way_that_the_language_does_not_have_is_refused() {
    for (code, way) in REFUSED {
        each(&[*way], KINDS, |stem, main, _, _| {
            assert_refused(stem, main, &[], &[*code])
        });
    }
}
