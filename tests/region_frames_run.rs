// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each way out of a `region` ends the frames that it leaves, and no other.
//!
//! The runtime holds 64 frames. A jump that leaves a frame open keeps it, so a program that takes
//! such a way 200 times stops at the 65th. A jump that ends one frame too many frees the records
//! of an outer region too early: `fill()` then takes their bytes. A jump that ends the region ends
//! the block of the code too: an exit call behind it is no program.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_frames_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, unused_names};
use common::region_forms::{REGION_ESCAPE, assert_refused_codes};

const DECLS: &str = "struct P { x: i64 }
enum E { A(i64), B }
fn may(c: i64) -> Result<i64, i64> { if c > 0 { return Err(1) }
 return Ok(c) }
fn fill() -> i64 { let mut i: i64 = 0
 let mut s: i64 = 0
 while i < 100 { let p: P = P { x: 9999 }
 s = s + p.x
 i = i + 1 }
 return s - s }
";

/// The name of a form, its functions, the body of `score()` and the number that it returns.
type Form = (&'static str, &'static str, &'static str, i64);

/// The body of `score()` that adds what `f` gives in 200 calls.
const CALLS: &str = "let mut i: i64 = 0
 let mut s: i64 = 0
 while i < 200 { s = s + f(1)
 i = i + 1 }
 return s";

/// The same for an `f` that gives a `Result`.
const ASKS: &str = "let mut i: i64 = 0
 let mut s: i64 = 0
 while i < 200 { s = s + match f(1) { Ok(v) => v, Err(e) => e, }
 i = i + 1 }
 return s";

/// Each form takes its way out 200 times.
const WAYS: &[Form] = &[
    (
        "return",
        "fn f(c: i64) -> i64 { region { if c > 0 { return 1 } }\n return 0 }",
        CALLS,
        200,
    ),
    (
        "return_of_a_field",
        "fn f(c: i64) -> i64 { region { let p: P = P { x: c }\n if c > 0 { return p.x } }\n return 0 }",
        CALLS,
        200,
    ),
    (
        "return_in_else",
        "fn f(c: i64) -> i64 { region { if c == 0 { let k: i64 = 0 } else { return 1 } }\n return 0 }",
        CALLS,
        200,
    ),
    (
        "return_in_a_match_arm",
        "fn f(c: i64) -> i64 { let e: E = E::A(c)\n region { match e { E::A(n) => { return n }, E::B => { let k: i64 = 0 }, } }\n return 0 }",
        CALLS,
        200,
    ),
    (
        "return_of_a_narrow_value",
        "fn g(c: i32) -> i32 { region { if c > 0 { return c } }\n return 0 }\nfn f(c: i64) -> i64 { let v: i32 = g(1)\n return v as i64 }",
        CALLS,
        200,
    ),
    (
        "return_through_two_regions_and_a_loop",
        "fn f(c: i64) -> i64 { region { let mut i: i64 = 0\n while i < 5 { i = i + 1\n region { if i == c { return i } } } }\n return 0 }",
        CALLS,
        200,
    ),
    (
        "question_mark",
        "fn f(c: i64) -> Result<i64, i64> { region { let v: i64 = may(c)? }\n return Ok(7) }",
        ASKS,
        200,
    ),
    (
        "question_mark_in_an_if_condition",
        "fn f(c: i64) -> Result<i64, i64> { region { if may(c)? > 5 { let k: i64 = 0 } }\n return Ok(7) }",
        ASKS,
        200,
    ),
    (
        "question_mark_in_a_loop_condition",
        "fn f(c: i64) -> Result<i64, i64> { region { let mut i: i64 = 0\n while i < may(c)? { i = i + 1 } }\n return Ok(7) }",
        ASKS,
        200,
    ),
    (
        "continue",
        "",
        "let mut i: i64 = 0\n while i < 200 { i = i + 1\n region { if i > 0 { continue } } }\n return i",
        200,
    ),
    (
        "continue_of_a_for_loop",
        "",
        "let mut s: i64 = 0\n for i in 0..200 { region { if i >= 0 { s = s + 1\n continue } } }\n return s",
        200,
    ),
    (
        "break",
        "",
        "let mut k: i64 = 0\n while k < 200 { while true { region { if k >= 0 { break } } }\n k = k + 1 }\n return k",
        200,
    ),
    (
        "break_out_of_two_regions",
        "",
        "let mut k: i64 = 0\n while k < 200 { let mut j: i64 = 0\n while j < 10 { region { region { j = j + 1\n if j == 2 { break } } } }\n k = k + 1 }\n return k",
        200,
    ),
    (
        "continue_out_of_two_regions",
        "",
        "let mut i: i64 = 0\n while i < 200 { i = i + 1\n region { region { if i > 0 { continue } } } }\n return i",
        200,
    ),
];

/// A record of an outer region is read after a jump out of an inner one. The runtime does not
/// stop these programs: each was right before the jumps ended frames, and stays right.
const KEPT: &[Form] = &[
    (
        "outer_after_a_break",
        "",
        "let mut r: i64 = 0\n region { let p: P = P { x: 7 }\n let mut i: i64 = 0\n while i < 3 { i = i + 1\n region { if i == 2 { break } } }\n let z: i64 = fill()\n r = p.x + z }\n return r",
        7,
    ),
    (
        "outer_after_a_continue",
        "",
        "let mut r: i64 = 0\n region { let p: P = P { x: 7 }\n let mut i: i64 = 0\n while i < 3 { i = i + 1\n region { if i == 2 { continue } } }\n let z: i64 = fill()\n r = p.x + z }\n return r",
        7,
    ),
    (
        "break_of_a_loop_in_the_region",
        "",
        "let mut r: i64 = 0\n region { let p: P = P { x: 7 }\n let mut i: i64 = 0\n while i < 3 { i = i + 1\n if i == 2 { break } }\n let z: i64 = fill()\n r = p.x + z }\n return r",
        7,
    ),
    (
        "outer_of_the_caller_after_a_return",
        "fn f(c: i64) -> i64 { region { region { if c > 0 { return 1 } } }\n return 0 }",
        "let mut r: i64 = 0\n region { let p: P = P { x: 7 }\n let k: i64 = f(1)\n let z: i64 = fill()\n r = p.x + k + z }\n return r",
        8,
    ),
    (
        "normal_end_in_1000_rounds",
        "",
        "let mut i: i64 = 0\n let mut s: i64 = 0\n while i < 1000 { region { let p: P = P { x: 1 }\n s = s + p.x }\n i = i + 1 }\n return s / 8",
        125,
    ),
];

/// The region ends with the jump, at its own level: nothing of the program is written behind it.
const AT_THE_END: &[Form] = &[
    (
        "break_after_a_push",
        "",
        "let mut o: array<P> = []\n while true { region { let a: P = P { x: 37 }\n o.push(a)\n break } }\n let z: i64 = fill()\n let v: P = o.get(0)\n return v.x + z",
        37,
    ),
    (
        "break_after_an_insert",
        "",
        "let mut m: map<i64, P> = {}\n while true { region { let a: P = P { x: 37 }\n m.insert(4, a)\n break } }\n let z: i64 = fill()\n let v: P = m.get(4)\n return v.x + z",
        37,
    ),
    (
        "break_after_an_append_to_a_field",
        "struct O { all: array<P> }",
        "let mut o: O = O { all: [] }\n while true { region { let a: P = P { x: 37 }\n o.all.push(a)\n break } }\n let z: i64 = fill()\n let v: P = o.all.get(0)\n return v.x + z",
        37,
    ),
    (
        "continue_after_a_push",
        "",
        "let mut o: array<P> = []\n let mut i: i64 = 0\n while i < 200 { i = i + 1\n region { let a: P = P { x: i }\n o.push(a)\n continue } }\n let z: i64 = fill()\n let v: P = o.get(36)\n return v.x + o.length - 200 + z",
        37,
    ),
    (
        "continue_of_a_for_loop_at_the_end",
        "",
        "let mut s: i64 = 0\n for i in 0..200 { region { let p: P = P { x: 1 }\n s = s + p.x\n continue } }\n return s",
        200,
    ),
    (
        "return_at_the_end",
        "fn f(c: i64) -> i64 { region { let p: P = P { x: c }\n return p.x } }",
        "let mut i: i64 = 0\n let mut s: i64 = 0\n while i < 200 { s = s + f(1)\n i = i + 1 }\n return s",
        200,
    ),
    (
        "break_out_of_an_if_with_a_region",
        "",
        "let mut k: i64 = 0\n let mut i: i64 = 0\n while i < 200 { i = i + 1\n while true { if i > 0 { region { let p: P = P { x: 1 }\n k = k + p.x\n break } }\n k = k + 100 } }\n return k",
        200,
    ),
    (
        "break_out_of_two_regions_at_the_end",
        "",
        "let mut k: i64 = 0\n let mut i: i64 = 0\n while i < 200 { i = i + 1\n while true { region { region { let p: P = P { x: 1 }\n k = k + p.x\n break } } } }\n return k",
        200,
    ),
    (
        "a_region_before_the_jump",
        "",
        "let mut o: array<P> = []\n while true { region { let a: P = P { x: 30 }\n o.push(a) }\n region { let b: P = P { x: 7 }\n o.push(b)\n break } }\n let z: i64 = fill()\n let v: P = o.get(0)\n let w: P = o.get(1)\n return v.x + w.x + z",
        37,
    ),
    (
        "code_behind_the_jump",
        "",
        "let mut k: i64 = 5\n while true { region { k = k + 1\n break\n k = k + 100 }\n k = k + 100 }\n return k",
        6,
    ),
];

/// A record that the region made leaves by `return`, and the caller reads it after `fill()`.
/// The check refuses it; the number is what the lowering gives.
const RECORD: Form = (
    "return_of_a_record",
    "fn f(c: i64) -> P { region { let p: P = P { x: 7 }\n if c > 0 { return p } }\n return P { x: 1 } }",
    "let mut i: i64 = 0\n let mut s: i64 = 0\n while i < 200 { let q: P = f(1)\n let z: i64 = fill()\n s = s + q.x + z\n i = i + 1 }\n return s / 7",
    // 200: kept by the lowering, in force when the check knows it.
    200,
);

/// The other ways a record leaves at the end of a region. The check refuses them too.
const REFUSED_AT_THE_END: &[Form] = &[
    (
        "break_after_an_assignment",
        "",
        "let mut v: P = P { x: 1 }\n while true { region { let a: P = P { x: 37 }\n v = a\n break } }\n let z: i64 = fill()\n return v.x + z",
        // 37: kept by the lowering, in force when the check knows it.
        37,
    ),
    (
        "return_of_a_record_at_the_end",
        "fn f(c: i64) -> P { region { let p: P = P { x: c }\n return p } }",
        "let v: P = f(37)\n let z: i64 = fill()\n return v.x + z",
        // 37: kept by the lowering, in force when the check knows it.
        37,
    ),
];

/// The program of one form.
fn program(functions: &str, body: &str) -> String {
    let names = unused_names();
    format!("{DECLS}{functions}\nfn score() -> i64 {{\n{names} {body}\n}}\n")
}

fn each(forms: &[Form]) {
    for (name, functions, body, expected) in forms {
        let main = program(functions, body);
        assert_build(&format!("region_frames_{name}"), &main, &[], *expected);
    }
}

fn each_refused(forms: &[Form]) {
    for (name, functions, body, _) in forms {
        assert_refused_codes(name, &program(functions, body), REGION_ESCAPE);
    }
}

#[test]
fn a_way_out_of_a_region_leaves_no_frame_open() {
    each(WAYS);
}

#[test]
fn a_jump_ends_no_frame_that_it_does_not_leave() {
    each(KEPT);
}

#[test]
fn a_record_that_leaves_by_return_is_refused() {
    each_refused(&[RECORD]);
}

#[test]
fn nothing_is_written_behind_a_jump_that_ends_a_region() {
    each(AT_THE_END);
    each_refused(REFUSED_AT_THE_END);
}
