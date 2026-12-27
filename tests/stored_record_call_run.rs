// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record of another layout that a function gets or gives back: refused where the lines of that
//! function, or the line that calls it, surely read a field at another place or of another type.
//! Everything else is a warning, and the program is built.
#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_build, assert_refused, check};

/// `(name, program)`: each one built, and gave another value than the fields that it names.
const REFUSED: &[(&str, &str)] = &[
    (
        "swapped_argument",
        r#"struct A { b: i64, s: i64 }
struct B { s: i64, b: i64 }
fn rd(p: A) -> i64 { return p.s; }
fn score() -> i64 { let b: B = B { s: 10, b: 3 }; return rd(b); }"#,
    ),
    (
        "swapped_literal_argument",
        r#"struct A { b: i64, s: i64 }
struct B { s: i64, b: i64 }
fn rd(p: A) -> i64 { return p.s; }
fn score() -> i64 { return rd(B { s: 10, b: 3 }); }"#,
    ),
    (
        "swapped_let",
        r#"struct A { b: i64, s: i64 }
struct B { s: i64, b: i64 }
fn score() -> i64 { let b: B = B { s: 10, b: 3 }; let a: A = b; return a.s; }"#,
    ),
    (
        "swapped_result",
        r#"struct A { b: i64, s: i64 }
struct B { s: i64, b: i64 }
fn mk() -> A { return B { s: 10, b: 3 }; }
fn score() -> i64 { return mk().s; }"#,
    ),
    (
        "argument_with_an_array_first",
        r#"struct A { pre: i64, xs: [i64; 2] }
struct B { xs: [i64; 3], pre: i64 }
fn read_a(r: A) -> i64 { return r.pre + r.xs[1]; }
fn score() -> i64 { let b: B = B { xs: [3, 4, 5], pre: 10 }; return read_a(b); }"#,
    ),
    (
        "argument_with_bytes",
        r#"struct A { bytes: [u8; 2], sibling: i64 }
struct B { sibling: i64, bytes: [u8; 3] }
fn read_a(p: A) -> i64 { return p.bytes[1] + p.sibling; }
fn score() -> i64 { let b: B = B { sibling: 10, bytes: [3, 4, 5] }; return read_a(b); }"#,
    ),
    (
        "literal_as_an_argument",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn f(a: A) -> i64 { return a.x; }
fn score() -> i64 { return f(B { y: 7.5, x: 4 }); }"#,
    ),
    (
        "result_read_at_the_call",
        r#"struct A { pre: i64, xs: [i64; 2] }
struct B { xs: [i64; 3], pre: i64 }
fn make() -> A { return B { xs: [3, 4, 5], pre: 10 }; }
fn score() -> i64 { return make().pre; }"#,
    ),
    (
        "result_read_by_its_name",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn make() -> A { return B { y: 7.5, x: 4 }; }
fn score() -> i64 { let a = make(); return a.x; }"#,
    ),
    (
        "field_behind_a_longer_array",
        r#"struct A { xs: [i64; 2], k: i64 }
struct B { xs: [i64; 3], k: i64 }
fn key(a: A) -> i64 { return a.k; }
fn score() -> i64 { return key(B { xs: [1, 2, 3], k: 7 }); }"#,
    ),
    (
        "fields_in_another_order",
        r#"struct A { x: i64, y: i64 }
struct B { y: i64, x: i64 }
fn score() -> i64 { let a: A = B { y: 3, x: 4 }; return a.x; }"#,
    ),
    (
        "argument_with_fields_in_another_order",
        r#"struct A { x: i64, y: i64 }
struct B { y: i64, x: i64 }
fn f(a: A) -> i64 { return a.x; }
fn score() -> i64 { return f(B { y: 3, x: 4 }); }"#,
    ),
    (
        "name_of_another_record",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn score() -> i64 { let b: B = B { y: 7.5, x: 4 }; let a: A = b; return a.x; }"#,
    ),
];

/// `(name, program)`: each one gives 7 and is built with a warning.
const WARNED: &[(&str, &str)] = &[
    (
        "the_field_that_is_read_is_at_its_place",
        r#"struct A { xs: [i64; 2] }
struct B { xs: [i64; 3] }
fn second(a: A) -> i64 { return a.xs[1]; }
fn score() -> i64 { let b: B = B { xs: [5, 7, 9] }; return second(b); }"#,
    ),
    (
        "fields_in_another_order_that_no_line_reads",
        r#"struct A { x: i64, y: i64 }
struct B { y: i64, x: i64 }
fn score() -> i64 { let a: A = B { y: 3, x: 4 }; return 7; }"#,
    ),
    (
        "a_name_of_a_smaller_type_that_holds_the_record",
        r#"struct Base { kind: i64 }
struct Big { kind: i64, x: i64 }
fn area(b: Base) -> i64 { let g: Big = b; return g.x; }
fn score() -> i64 { return area(Big { kind: 1, x: 7 }); }"#,
    ),
    (
        "a_name_of_another_type_that_holds_the_record",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn f(a: A) -> i64 { return a.x; }
fn score() -> i64 { let b: B = A { x: 7 }; return f(b); }"#,
    ),
    (
        "a_name_that_gets_the_right_record_later",
        r#"struct A { x: i64, y: i64 }
struct B { y: i64, x: i64 }
fn f(a: A) -> i64 { return a.x; }
fn score() -> i64 { let mut b: B = B { y: 3, x: 4 }; b = A { x: 7, y: 5 }; return f(b); }"#,
    ),
    (
        "a_field_at_its_byte_behind_one_more_field",
        r#"struct A { a: i32, b: i64 }
struct B { a: i32, c: i32, b: i64 }
fn f(p: A) -> i64 { return p.b; }
fn score() -> i64 { return f(B { a: 1, c: 2, b: 7 }); }"#,
    ),
    (
        "a_name_with_stores_into_its_fields",
        r#"struct A { x: i64, y: i64 }
struct B { y: i64, x: i64 }
fn f(a: A) -> i64 { return a.x; }
fn score() -> i64 { let mut b: B = B { y: 3, x: 4 }; b.y = 7; b.x = 7; return f(b); }"#,
    ),
    (
        "a_result_with_its_own_type_again",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn make() -> A { return B { y: 7.5, x: 7 }; }
fn score() -> i64 { let b: B = make(); return b.x; }"#,
    ),
    (
        "zeros_in_another_order",
        r#"struct A { x: i64, y: i64 }
struct B { y: i64, x: i64 }
fn score() -> i64 { let a: A = B { y: 0, x: 0 }; return a.x + 7; }"#,
    ),
    (
        "a_read_in_a_branch_of_the_function",
        r#"struct A { k: i64, x: i64 }
struct B { k: i64, x: f64 }
fn f(a: A) -> i64 { if a.k == 0 { return a.x; } return a.k; }
fn score() -> i64 { return f(B { k: 7, x: 2.5 }); }"#,
    ),
    (
        "a_result_with_the_right_field",
        r#"struct A { k: i64, x: i64 }
struct B { k: i64, x: f64 }
fn make() -> A { return B { k: 7, x: 2.5 }; }
fn score() -> i64 { return make().k; }"#,
    ),
    (
        "one_of_two_results",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn make(c: i64) -> A { if c > 0 { return A { x: 7 }; } return B { y: 7.5, x: 4 }; }
fn score() -> i64 { return make(1).x; }"#,
    ),
    (
        "one_arm_of_an_if",
        r#"struct A { x: i64, y: i64 }
struct B { y: i64, x: i64 }
fn pick(k: i64) -> i64 { let a: A = if k > 0 { A { x: 7, y: 2 } } else { B { y: 3, x: 4 } }; return a.x; }
fn score() -> i64 { return pick(1); }"#,
    ),
    (
        "one_arm_of_a_match",
        r#"struct A { x: i64, y: i64 }
struct B { y: i64, x: i64 }
fn pick(k: i64) -> i64 { let a: A = match k { 1 => A { x: 7, y: 2 }, _ => B { y: 3, x: 4 } }; return a.x; }
fn score() -> i64 { return pick(1); }"#,
    ),
    (
        "one_arm_at_the_end_of_a_function",
        r#"struct A { x: i64, y: i64 }
struct B { y: i64, x: i64 }
fn make(k: i64) -> A { if k > 0 { A { x: 7, y: 2 } } else { B { y: 3, x: 4 } } }
fn score() -> i64 { return make(1).x; }"#,
    ),
];

#[test]
fn a_record_that_is_surely_misread_behind_a_call_is_refused() {
    for (name, program) in REFUSED {
        let (status, log) = check(&format!("record_call_check_{name}"), program, &[]);
        assert_eq!(status, 1, "{name}:\n{log}");
        assert!(
            log.contains("E2001") && log.contains("here, and this is"),
            "{name}:\n{log}"
        );
        assert_refused(&format!("record_call_{name}"), program, &[], &["E2001"]);
    }
}

#[test]
fn a_record_that_is_read_rightly_or_perhaps_not_at_all_is_warned() {
    for (name, program) in WARNED {
        let (status, log) = check(&format!("record_call_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(log.contains("here, and this is"), "{name}:\n{log}");
        assert_build(&format!("record_call_{name}"), program, &[], 7);
    }
}

#[test]
fn arms_with_records_of_one_layout_are_warned_of_the_next_release() {
    let program = r#"struct A { x: i64, y: i64 }
struct C { x: i64, y: i64 }
fn pick(k: i64) -> i64 { let a: A = if k > 0 { A { x: 7, y: 2 } } else { C { x: 3, y: 4 } }; return a.x; }
fn score() -> i64 { return pick(1); }"#;
    let (status, log) = check("record_call_check_one_layout", program, &[]);
    assert_eq!(status, 0, "{log}");
    assert_eq!(log.matches("refused from 0.11 on").count(), 1, "{log}");
    assert_build("record_call_one_layout", program, &[], 7);
}
