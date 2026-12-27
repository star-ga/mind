// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record of another layout at a place with a declared type is E2001 (more of them stand in
//! `stored_other_layout_run`). A value of another kind that may be read rightly there is a warning. A
//! literal with a module path names the fields of that module's struct.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_both, assert_build, assert_refused, check, eval_passes};

/// `(name, program)`: each one built, and read a field of another type.
const REFUSED: &[(&str, &str)] = &[
    (
        "binding",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn score() -> i64 { let a: A = B { y: 7.5, x: 4 }; return a.x; }"#,
    ),
    (
        "assignment",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn score() -> i64 { let mut a: A = A { x: 1 }; a = B { y: 7.5, x: 4 }; return a.x; }"#,
    ),
    (
        "fewer_fields",
        r#"struct A { x: i64, y: i64 }
struct B { x: i64 }
fn score() -> i64 { let a: A = B { x: 4 }; return a.y; }"#,
    ),
    (
        "nested_layout",
        r#"struct N { x: i64 }
struct M { x: f64 }
struct A { p: N }
struct B { p: M }
fn score() -> i64 { let a: A = B { p: M { x: 7.5 } }; return a.p.x; }"#,
    ),
];

/// `(name, program)`: each one gets a warning, is built and gives 7. An enum with parts is the
/// address of its value.
const OTHER_PARTS: &[(&str, &str)] = &[
    (
        "a_plain_enum_as_a_record",
        r#"enum E { P, Q }
struct A { x: i64 }
fn score() -> i64 { let a: A = E::Q; return 7; }"#,
    ),
    (
        "another_enum_in_a_variable",
        r#"enum E1 { Dot, C(i64) }
enum E2 { P(i64), Q }
fn score() -> i64 { let e: E1 = E2::P(5); return 7; }"#,
    ),
    (
        "a_plain_enum_as_an_argument",
        r#"enum E1 { Dot, C(i64) }
enum E2 { P, Q }
fn f(e: E1) -> i64 { return 7; }
fn score() -> i64 { return f(E2::Q); }"#,
    ),
    (
        "a_record_as_a_result",
        r#"enum E1 { Dot, C(i64) }
struct A { x: i64 }
fn mk() -> E1 { return A { x: 5 }; }
fn score() -> i64 { let e: E1 = mk(); return 7; }"#,
    ),
    (
        "a_variant_that_both_enums_have_in_a_list",
        r#"enum A { Dot, C(i64) }
enum B { Dot, C(i64), Sq(i64) }
fn score() -> i64 { let mut v: array<A> = []; v.push(B::C(7)); let a: A = v[0]; return match a { A::Dot => 1, A::C(r) => r }; }"#,
    ),
    (
        "a_tuple_in_a_list_of_records",
        r#"struct P { x: i64, y: i64 }
fn score() -> i64 { let mut v: array<P> = []; v.push((3, 4)); let p: P = v[0]; return p.x + p.y; }"#,
    ),
    (
        "an_enum_in_a_field_of_a_record_type",
        r#"enum E1 { Dot, C(i64) }
struct A { x: i64 }
struct H { a: A }
fn score() -> i64 { let h: H = H { a: E1::C(5) }; return 7; }"#,
    ),
];

#[test]
fn a_value_that_the_build_reads_rightly_or_not_at_all_gets_a_warning() {
    for (name, program) in OTHER_PARTS {
        let (status, log) = check(&format!("layout_parts_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(log.contains("and this is"), "{name}:\n{log}");
        assert_build(&format!("layout_parts_{name}"), program, &[], 7);
    }
}

/// An enum of another module, beside another enum and a record there.
const SHAPES: &[(&str, &str)] = &[(
    "geo",
    "pub enum Shape { Dot, Side(i64) }\npub enum Form { X(i64), Y }\npub struct P { pub x: i64 }",
)];

#[test]
fn an_enum_of_another_module_in_another_place_gets_a_warning() {
    for (name, element) in [("other_enum", "geo.Shape"), ("record", "geo.P")] {
        let program = format!(
            "import geo;\nfn score() -> i64 {{ let mut v: array<{element}> = []; \
             v.push(geo.Form.X(3)); return v.length; }}"
        );
        let (status, log) = check(&format!("enum_warn_check_{name}"), &program, SHAPES);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(log.contains("and this is"), "{name}:\n{log}");
        assert_both(&format!("enum_warned_{name}"), &program, SHAPES, 1);
    }
}

/// Two modules with a struct `S`; `other.S` has a field that the other one has not.
const TWO: &[(&str, &str)] = &[
    ("base", r#"pub struct S { pub a: i64 }"#),
    ("other", r#"pub struct S { pub b: i64, pub a: i64 }"#),
];

#[test]
fn another_layout_is_refused() {
    for (name, program) in REFUSED {
        let (status, log) = check(&format!("layout_check_{name}"), program, &[]);
        assert_eq!(status, 1, "{name}:\n{log}");
        assert!(
            log.contains("E2001") && log.contains("here, and this is"),
            "{name}:\n{log}"
        );
        assert_refused(&format!("layout_build_{name}"), program, &[], &["E2001"]);
        let (ok, log) = eval_passes(&format!("layout_test_{name}"), program, &[], 0);
        assert!(!ok && log.contains("here, and this is"), "{name}:\n{log}");
    }
}

#[test]
fn a_literal_with_a_path_names_each_field_of_that_struct() {
    for (name, program) in [
        (
            "typed",
            r#"import base;
import other;
fn score() -> i64 { let s: other.S = other.S { a: 3 }; return s.a; }"#,
        ),
        (
            "inferred",
            r#"import base;
import other;
fn score() -> i64 { let s = other.S { a: 3 }; return s.a; }"#,
        ),
    ] {
        let (status, log) = check(&format!("path_check_{name}"), program, TWO);
        assert_eq!(status, 1, "{name}:\n{log}");
        assert!(log.contains("has no value for field `b`"), "{name}:\n{log}");
        assert_refused(&format!("path_build_{name}"), program, TWO, &["E2001"]);
    }
}
