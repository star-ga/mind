// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The right neighbours of `stored_record_layout_run`: a record with the declared fields first, a
//! value of a plain enum, which is its number, and a literal with a module path that names each
//! field stay accepted.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_both, assert_build, assert_refused, check};

/// `(name, program, modules, score)`: each one is right and stays so.
#[allow(clippy::type_complexity)]
const RIGHT: &[(&str, &str, &[(&str, &str)], i64)] = &[
    (
        "same_record",
        r#"struct P { x: i64 }
fn score() -> i64 { let a: P = P { x: 3 }; return a.x; }"#,
        &[],
        3,
    ),
    (
        "same_fields",
        r#"struct A { x: i64 }
struct B { x: i64 }
fn score() -> i64 { let a: A = B { x: 4 }; return a.x; }"#,
        &[],
        4,
    ),
    (
        "two_spellings_of_vec",
        r#"struct A { x: Vec, k: i64 }
struct B { x: Vec<i64>, k: i64 }
fn score() -> i64 { let a: A = B { x: vec_new(), k: 7 }; let held: Vec = a.x; return a.k; }"#,
        &[],
        7,
    ),
    (
        "more_fields",
        r#"struct A { x: i64 }
struct B { x: i64, y: i64 }
fn score() -> i64 { let a: A = B { x: 4, y: 9 }; return a.x; }"#,
        &[],
        4,
    ),
    (
        "more_fields_argument",
        r#"struct A { x: i64 }
struct B { x: i64, y: i64 }
fn f(a: A) -> i64 { return a.x; }
fn score() -> i64 { return f(B { x: 4, y: 1 }); }"#,
        &[],
        4,
    ),
    (
        "more_fields_result",
        r#"struct A { x: i64 }
struct B { x: i64, y: i64 }
fn mk() -> A { return B { x: 4, y: 1 }; }
fn score() -> i64 { let a: A = mk(); return a.x; }"#,
        &[],
        4,
    ),
    (
        "more_fields_field",
        r#"struct A { x: i64 }
struct B { x: i64, y: i64 }
struct H { a: A }
fn score() -> i64 { let h: H = H { a: B { x: 6, y: 1 } }; return h.a.x; }"#,
        &[],
        6,
    ),
    (
        "more_fields_assignment",
        r#"struct A { x: i64 }
struct B { x: i64, y: i64 }
fn score() -> i64 { let mut a: A = A { x: 1 }; a = B { x: 5, y: 2 }; return a.x; }"#,
        &[],
        5,
    ),
    (
        "alias",
        r#"struct P { x: i64 }
type Q = P;
fn score() -> i64 { let a: Q = P { x: 7 }; let b: P = a; return b.x; }"#,
        &[],
        7,
    ),
    (
        "passed_on",
        r#"struct P { x: i64 }
fn pass(a: P) -> i64 { return last(a); }
fn last(a: P) -> i64 { return a.x; }
fn score() -> i64 { let p: P = P { x: 9 }; return pass(p); }"#,
        &[],
        9,
    ),
    (
        "nested_record",
        r#"struct N { x: i64 }
struct M { x: i64 }
struct A { p: N, k: i64 }
struct B { p: M, k: i64 }
fn score() -> i64 { let a: A = B { p: M { x: 2 }, k: 3 }; return a.p.x + a.k; }"#,
        &[],
        5,
    ),
    (
        "string_field",
        r#"struct A { s: string }
struct B { s: String, k: i64 }
import std.string;
fn score() -> i64 { let a: A = B { s: "ab", k: 1 }; return 2; }"#,
        &[],
        2,
    ),
    (
        "record_of_itself",
        r#"struct L { n: i64, next: L }
struct K { n: i64, next: K }
fn score() -> i64 { let a: L = K { n: 4, next: 0 }; return a.n; }"#,
        &[],
        4,
    ),
    (
        "negative_mark",
        r#"struct P { x: i64 }
fn score() -> i64 { let a: P = -1; return 1; }"#,
        &[],
        1,
    ),
    (
        "null_as_option",
        r#"fn score() -> i64 { let o: Option<i64> = 0; let r: Result<i64, i64> = -1; return 1; }"#,
        &[],
        1,
    ),
    (
        "null_as_string",
        r#"fn score() -> i64 { let s: string = 0; let t: string = -1; return 1; }"#,
        &[],
        1,
    ),
    (
        "two_names_of_a_struct",
        r#"import base;
fn score() -> i64 { let s: base.S = base.mk(); let t: S = s; return base.get(t); }"#,
        &[(
            "base",
            r#"pub struct S { pub a: i64 }
pub enum C { R, G }
pub fn mk() -> S { return S { a: 4 }; }
pub fn get(s: S) -> i64 { return s.a; }
pub fn col() -> C { return C::G; }"#,
        )],
        4,
    ),
    (
        "other_name_to_module",
        r#"import base;
struct T { a: i64 }
fn score() -> i64 { return base.get(T { a: 6 }); }"#,
        &[(
            "base",
            r#"pub struct S { pub a: i64 }
pub enum C { R, G }
pub fn mk() -> S { return S { a: 4 }; }
pub fn get(s: S) -> i64 { return s.a; }
pub fn col() -> C { return C::G; }"#,
        )],
        6,
    ),
    (
        "other_name_from_module",
        r#"import base;
struct T { a: i64 }
fn score() -> i64 { let s: base.S = T { a: 6 }; return s.a; }"#,
        &[(
            "base",
            r#"pub struct S { pub a: i64 }
pub enum C { R, G }
pub fn mk() -> S { return S { a: 4 }; }
pub fn get(s: S) -> i64 { return s.a; }
pub fn col() -> C { return C::G; }"#,
        )],
        6,
    ),
    (
        "path_literal",
        r#"import base;
fn score() -> i64 { let s: S = base.S { a: 5 }; return base.get(s); }"#,
        &[(
            "base",
            r#"pub struct S { pub a: i64 }
pub enum C { R, G }
pub fn mk() -> S { return S { a: 4 }; }
pub fn get(s: S) -> i64 { return s.a; }
pub fn col() -> C { return C::G; }"#,
        )],
        5,
    ),
];

/// As [`RIGHT`], for the forms that `mindc test` does not run.
#[allow(clippy::type_complexity)]
const BUILT: &[(&str, &str, &[(&str, &str)], i64)] = &[
    (
        "a_float_of_another_width",
        r#"struct A { x: f64, n: i64 }
struct B { x: f32, n: i64 }
fn score() -> i64 { let a: A = B { x: 1.5, n: 7 }; if a.x == 1.5 { return a.n; } return 9; }"#,
        &[],
        7,
    ),
    (
        "two_enums_with_equal_variants",
        r#"enum S { Dot, C(i64) }
enum F { Dot, C(i64) }
struct A { s: S }
struct B { s: F }
fn score() -> i64 { let a: A = B { s: F::C(7) }; return match a.s { S::Dot => 1, S::C(r) => r }; }"#,
        &[],
        7,
    ),
    (
        "enum_same_variant",
        r#"enum A { P, Q }
enum B { P, Q }
fn score() -> i64 { let a: A = B::Q; return match a { A::P => 1, A::Q => 2, }; }"#,
        &[],
        2,
    ),
    (
        "enum_subset_from_a_name",
        r#"enum A { P, Q, T }
enum B { P, Q }
fn score() -> i64 { let b: B = B::Q; let a: A = b; return match a { A::P => 1, A::Q => 2, A::T => 3, }; }"#,
        &[],
        2,
    ),
    (
        "enum_shared_variant",
        r#"enum A { P, Q }
enum B { P, S }
fn score() -> i64 { let a: A = B::P; return match a { A::P => 1, A::Q => 2, }; }"#,
        &[],
        1,
    ),
    (
        "variant_argument",
        r#"enum A { P, Q }
fn f(a: A) -> i64 { return match a { A::P => 1, A::Q => 2, }; }
fn score() -> i64 { return f(A::Q) + f(P); }"#,
        &[],
        3,
    ),
    (
        "enum_shared_result",
        r#"enum A { P, Q }
enum B { P, Q }
fn mk() -> A { return B::Q; }
fn score() -> i64 { let a: A = mk(); return match a { A::P => 1, A::Q => 2, }; }"#,
        &[],
        2,
    ),
    (
        "enum_shared_entry",
        r#"enum A { P, Q }
enum B { P, Q }
fn score() -> i64 { let v: array<A> = [B::Q]; let a: A = v[0]; return match a { A::P => 1, A::Q => 2, }; }"#,
        &[],
        2,
    ),
    (
        "an_enum_with_parts_in_an_i64_field",
        r#"enum S { Dot, C(i64) }
struct A { e: i64 }
struct B { e: S }
fn show(s: S) -> i64 { return match s { S::Dot => 1, S::C(r) => r }; }
fn score() -> i64 { let a: A = B { e: S::C(7) }; return show(a.e); }"#,
        &[],
        7,
    ),
    (
        "literal_into_a_name_of_a_written_type",
        r#"fn pair() -> (array<string>, i64) { let v: array<string> = []; return (v, 1); }
fn score() -> i64 { let t: (array<string>, i64) = pair(); let names: array<string> = t.0; names.push("a"); return t.1; }"#,
        &[],
        1,
    ),
    (
        "tail_local_hides_parameter_in_a_named_list",
        r#"fn rows(p: string) -> array<(i64, i64)> { let p: (i64, i64) = (string_len(p), 2); let out: array<(i64, i64)> = [p]; out }
fn score() -> i64 { let v = rows("abc"); let t: (i64, i64) = v[0]; return t.0 + t.1; }"#,
        &[],
        5,
    ),
    (
        "path_literal_of_two",
        r#"import base;
import other;
fn score() -> i64 { let s: other.S = other.S { a: 3, b: 4 }; return other.sum(s); }"#,
        &[
            (
                "base",
                r#"pub struct S { pub a: i64 }
pub enum C { R, G }
pub fn mk() -> S { return S { a: 4 }; }
pub fn get(s: S) -> i64 { return s.a; }
pub fn col() -> C { return C::G; }"#,
            ),
            (
                "other",
                r#"pub struct S { pub b: i64, pub a: i64 }
pub fn sum(s: S) -> i64 { return s.a * 10 + s.b; }"#,
            ),
        ],
        34,
    ),
];

#[test]
fn a_right_value_stays() {
    for (name, program, modules, score) in RIGHT {
        assert_both(&format!("layout_right_{name}"), program, modules, *score);
    }
    for (name, program, modules, score) in BUILT {
        assert_build(&format!("layout_right_{name}"), program, modules, *score);
    }
}

/// A written number is the address of no value: a read is refused, else there is a warning.
#[test]
fn a_written_number_in_the_place_of_an_address_is_refused() {
    let option = "match o { Some(x) => x, None => 0 }";
    let result = "match o { Ok(x) => x, Err(e) => e }";
    for (ty, form, read) in [
        ("Option<i64>", "write `Some(x)` or `None`", option),
        ("Result<i64, i64>", "[E2001]", result),
        ("string", "write the text in quotes", "o.length"),
    ] {
        let program = |end: &str| format!("fn score() -> i64 {{ let o: {ty} = 5; return {end}; }}");
        let stem = format!("right_number_{}", &ty[..6]);
        assert_refused(&stem, &program(read), &[], &["[E2001]", form]);
        let (status, log) = check(&format!("{stem}_check"), &program("1"), &[]);
        assert!(status == 0 && log.contains("value_change"), "{stem}: {log}");
        assert_both(&format!("{stem}_unread"), &program("1"), &[], 1);
    }
}

/// Known limit: a right list in brackets in a tail is refused where its local hides a parameter.
/// The form that builds is `tail_local_hides_parameter_in_a_named_list` of `RIGHT`.
#[test]
fn a_local_that_hides_a_parameter_in_a_list_in_a_tail_is_refused() {
    let program = r#"fn rows(p: string) -> array<(i64, i64)> { let p: (i64, i64) = (string_len(p), 2); [p] }
fn score() -> i64 { let v = rows("abc"); let t: (i64, i64) = v[0]; return t.0 + t.1; }"#;
    let (status, log) = check("layout_right_hidden_check", program, &[]);
    assert!(status == 1 && log.contains("E2032"), "{log}");
    assert_refused("layout_right_hidden", program, &[], &["E2032"]);
}

/// A method on a name that a `let` of a tuple gave has no type: the build refuses it by name.
/// The form that builds is `literal_into_a_name_of_a_written_type` of `RIGHT`.
#[test]
fn a_method_on_a_name_taken_apart_is_refused_by_the_build() {
    let program = r#"fn pair() -> (array<array<string>>, i64) { let v: array<array<string>> = []; return (v, 1); }
fn score() -> i64 { let (names, n) = pair(); names.push([5]); return n; }"#;
    let needles = ["[E6009]", "the type of the receiver is unknown"];
    assert_refused("layout_right_taken_apart", program, &[], &needles);
}

/// A method on a name of a pattern or of a tuple `let`: `check` warns, the build refuses it. The form that
/// builds is `literal_into_a_name_of_a_written_type` of `RIGHT`.
const UNTYPED_NAME: &[(&str, &str)] = &[
    (
        "name_of_a_pattern",
        r#"fn score() -> i64 { let o: Option<array<string>> = None; match o { Some(v) => { v.push(5); } None => {} } return 0; }"#,
    ),
    (
        "name_of_a_tuple_let",
        r#"fn pair() -> (array<string>, i64) { let v: array<string> = []; return (v, 1); }
fn score() -> i64 { let (names, n) = pair(); names.push(5); return n; }"#,
    ),
];

#[test]
fn a_method_on_a_name_without_a_type_is_refused_by_the_build() {
    for (name, program) in UNTYPED_NAME {
        let (status, log) = check(&format!("stored_untyped_check_{name}"), program, &[]);
        assert!(status == 0 && log.contains("and this is"), "{name}:\n{log}");
        let needles = ["[E6009]", "the type of the receiver is unknown"];
        assert_refused(&format!("stored_untyped_{name}"), program, &[], &needles);
    }
}
