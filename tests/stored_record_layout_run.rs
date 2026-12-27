// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record of another name at a place with a declared type is E2001, whatever its layout is and
//! whatever is read of it. An enum with parts at the place of another one is a warning. A literal
//! with a module path names the fields of that module's struct.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{
    Modules, assert_both, assert_build, assert_refused, check, eval_passes,
};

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

/// `(name, program)`: no line of these reads a wrong word, and the type is another one.
const OTHER_NAME: &[(&str, &str)] = &[
    (
        "a_read_that_nothing_uses",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn score() -> i64 { let a: A = B { y: 7.5, x: 4 }; let s: i64 = a.x; return 7; }"#,
    ),
    (
        "narrow_field_of_a_wide_record",
        r#"struct A { x: i32, k: i64 }
struct B { x: i64, k: i64 }
fn score() -> i64 { let a: A = B { x: 0, k: 7 }; return 7; }"#,
    ),
    (
        "narrow_alias_field_of_a_wide_record",
        r#"type Id = i32;
struct A { x: Id, k: i64 }
struct B { x: i64, k: i64 }
fn score() -> i64 { let a: A = B { x: 0, k: 7 }; return 7; }"#,
    ),
    (
        "wide_field_of_a_narrow_record",
        r#"struct A { x: i64, k: i64 }
struct B { x: i32, k: i64 }
fn score() -> i64 { let a: A = B { x: 0, k: 7 }; return 7; }"#,
    ),
    (
        "text_of_a_number",
        r#"struct A { x: string, k: i64 }
struct B { x: i64, k: i64 }
fn score() -> i64 { let a: A = B { x: 0, k: 7 }; return a.k; }"#,
    ),
    (
        "record_of_a_number",
        r#"struct N { v: i64 }
struct A { x: N, k: i64 }
struct B { x: i64, k: i64 }
fn f(a: A) -> i64 { return a.k; }
fn score() -> i64 { return f(B { x: 0, k: 7 }); }"#,
    ),
    (
        "number_of_a_record",
        r#"struct N { v: i64 }
struct A { x: i64, k: i64 }
struct B { x: N, k: i64 }
fn score() -> i64 { let a: A = B { x: N { v: 1 }, k: 7 }; return a.k; }"#,
    ),
    (
        "float_of_a_number",
        r#"struct A { y: f64, k: i64 }
struct B { y: i64, k: i64 }
struct H { a: A }
fn score() -> i64 { let h: H = H { a: B { y: 1, k: 7 } }; return h.a.k; }"#,
    ),
    (
        "one_field_less",
        r#"struct A { k: i64, y: i64 }
struct B { k: i64 }
fn score() -> i64 { let a: A = B { k: 7 }; return a.k; }"#,
    ),
    (
        "another_value_reads",
        r#"struct A { k: i64, name: string }
struct B { k: i64, n: i64 }
fn size(a: A) -> i64 { return string_len(a.name); }
fn key(a: A) -> i64 { return a.k; }
fn score() -> i64 { return key(B { k: 4, n: 0 }) + size(A { k: 1, name: "abc" }); }"#,
    ),
    (
        "tagged_list",
        r#"struct Num { kind: i64, value: i64 }
struct Txt { kind: i64, value: string }
fn score() -> i64 {
    let mut rows: array<Num> = [];
    rows.push(Num { kind: 0, value: 7 });
    rows.push(Txt { kind: 1, value: "x" });
    let mut sum: i64 = 0;
    for r in rows { if r.kind == 0 { sum = sum + r.value; } }
    return sum;
}"#,
    ),
    (
        "argument_that_is_read",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn f(a: A) -> i64 { let got: i64 = a.x; return 7; }
fn score() -> i64 { return f(B { y: 7.5, x: 4 }); }"#,
    ),
    (
        "field_of_a_literal",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
struct H { a: A }
fn score() -> i64 { let h: H = H { a: B { y: 7.5, x: 4 } }; let got: i64 = h.a.x; return 7; }"#,
    ),
    (
        "assigned_field",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
struct H { a: A }
fn score() -> i64 { let mut h: H = H { a: A { x: 1 } }; h.a = B { y: 7.5, x: 4 }; let got: i64 = h.a.x; return 7; }"#,
    ),
    (
        "result_of_a_function",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn mk() -> A { return B { y: 7.5, x: 4 }; }
fn score() -> i64 { let a: A = mk(); let got: i64 = a.x; return 7; }"#,
    ),
    (
        "tail_of_a_function",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn mk() -> A { let b: B = B { y: 7.5, x: 4 }; b }
fn score() -> i64 { let a: A = mk(); let got: i64 = a.x; return 7; }"#,
    ),
    (
        "read_in_a_branch",
        r#"struct A { x: i64, k: i64 }
struct B { y: f64, k: i64 }
fn score() -> i64 { let a: A = B { y: 7.5, k: 7 }; if a.k == 0 { return a.x; } return 7; }"#,
    ),
    (
        "assigned_again_before_the_read",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn score() -> i64 { let mut a: A = B { y: 7.5, x: 4 }; a = A { x: 7 }; return a.x; }"#,
    ),
    (
        "record_in_a_list",
        r#"struct A { x: i64 }
struct B { y: f64, z: i64 }
fn score() -> i64 { let mut v: array<A> = []; v.push(B { y: 7.5, z: 2 }); return 7; }"#,
    ),
    (
        "handle_of_a_text_in_an_i64",
        r#"struct A { x: i64, k: i64 }
struct B { x: string, k: i64 }
fn score() -> i64 { let a: A = B { x: "ab", k: 7 }; let held: i64 = a.x; return a.k; }"#,
    ),
    (
        "in_a_list",
        r#"struct A { x: string, k: i64 }
struct B { x: i64, k: i64 }
fn score() -> i64 { let mut v: array<A> = []; v.push(B { x: 0, k: 7 }); let a: A = v[0]; return a.k; }"#,
    ),
];

#[test]
fn another_record_that_no_line_reads_wrongly_is_refused() {
    for (name, program) in OTHER_NAME {
        assert_other(name, program, &[]);
    }
    let by_call = r#"struct A { x: i64 }
struct B { y: f64, z: i64 }
fn score() -> i64 { let mut v: Vec<A> = vec_new(); v = vec_push(v, B { y: 7.5, z: 2 }); return 7; }"#;
    assert_other("vec_call", by_call, &[]);
}

#[test]
fn a_record_given_to_a_function_that_reads_no_field_is_refused() {
    let base = "pub struct S { pub a: i64 }\npub fn seven(s: S) -> i64 { return 7; }";
    let program = r#"import base;
struct T { a: f64 }
fn score() -> i64 { return base.seven(T { a: 7.5 }); }"#;
    assert_other("module_argument", program, &[("base", base)]);
    let right = "import base;\nfn score() -> i64 { return base.seven(base.S { a: 7 }); }";
    assert_build("layout_module_argument_right", right, &[("base", base)], 7);
}

/// `(name, program)`: each one gets a warning, is built and gives 7. An enum with parts is the
/// address of its value.
const OTHER_PARTS: &[(&str, &str)] = &[
    (
        "another_enum_in_a_variable",
        r#"enum E1 { Dot, C(i64) }
enum E2 { P(i64), Q }
fn score() -> i64 { let e: E1 = E2::P(5); return 7; }"#,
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
];

/// `(name, program)`: another value at the place of a record, and a number at the place of an enum
/// with parts, which is an address.
const OTHER_KIND: &[(&str, &str)] = &[
    (
        "a_plain_enum_as_a_record",
        r#"enum E { P, Q }
struct A { x: i64 }
fn score() -> i64 { let a: A = E::Q; return 7; }"#,
    ),
    (
        "two_floats_of_other_widths",
        r#"struct A { x: f64, y: f64 }
struct B { y: f32, x: f32 }
fn score() -> i64 { let a: A = B { y: 3.0, x: 4.0 }; return 7; }"#,
    ),
    (
        "a_zero_read_as_a_text",
        r#"struct A { x: string, k: i64 }
struct B { x: i64, k: i64 }
fn keep(s: string) -> i64 { return 7; }
fn score() -> i64 { let a: A = B { x: 0, k: 7 }; return keep(a.x); }"#,
    ),
    (
        "a_variant_that_both_enums_have",
        r#"enum E1 { Dot, C(i64) }
enum E2 { Dot, C(i64), Sq(i64) }
struct A { e: E1 }
struct B { e: E2 }
fn score() -> i64 { let a: A = B { e: E2::C(7) }; return match a.e { E1::Dot => 1, E1::C(r) => r }; }"#,
    ),
    (
        "a_plain_enum_as_an_argument",
        r#"enum E1 { Dot, C(i64) }
enum E2 { P, Q }
fn f(e: E1) -> i64 { return 7; }
fn score() -> i64 { return f(E2::Q); }"#,
    ),
    (
        "a_tuple_in_a_list_of_records",
        r#"struct P { x: i64, y: i64 }
fn score() -> i64 { let mut v: array<P> = []; v.push((3, 4)); let p: P = v[0]; return p.x + p.y; }"#,
    ),
    (
        "a_variant_that_both_enums_have_in_a_field",
        r#"enum S { Dot, C(i64) }
enum F { Dot, R(string) }
struct A { s: S }
struct B { s: F }
fn score() -> i64 { let a: A = B { s: F::Dot }; return match a.s { S::Dot => 7, S::C(r) => r }; }"#,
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
fn a_value_of_another_kind_is_refused() {
    for (name, program) in OTHER_KIND {
        assert_other(name, program, &[]);
    }
}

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
    let program = |element: &str| {
        format!(
            "import geo;\nfn score() -> i64 {{ let mut v: array<{element}> = []; \
             v.push(geo.Form.X(3)); return v.length; }}"
        )
    };
    let shape = program("geo.Shape");
    let (status, log) = check("enum_warn_check_other_enum", &shape, SHAPES);
    assert_eq!(status, 0, "{log}");
    assert!(log.contains("and this is"), "{log}");
    assert_both("enum_warned_other_enum", &shape, SHAPES, 1);
    assert_other("enum_of_another_module", &program("geo.P"), SHAPES);
}

/// Two modules with a struct `S`; `other.S` has a field that the other one has not.
const TWO: &[(&str, &str)] = &[
    ("base", r#"pub struct S { pub a: i64 }"#),
    ("other", r#"pub struct S { pub b: i64, pub a: i64 }"#),
];

fn assert_other(name: &str, program: &str, modules: Modules) {
    let (status, log) = check(&format!("layout_check_{name}"), program, modules);
    assert_eq!(status, 1, "{name}:\n{log}");
    assert!(
        log.contains("E2001") && log.contains("here, and this is"),
        "{name}:\n{log}"
    );
    assert_refused(
        &format!("layout_build_{name}"),
        program,
        modules,
        &["E2001"],
    );
    let (ok, log) = eval_passes(&format!("layout_test_{name}"), program, modules, 0);
    assert!(!ok && log.contains("here, and this is"), "{name}:\n{log}");
}

#[test]
fn another_layout_is_refused() {
    for (name, program) in REFUSED {
        assert_other(name, program, &[]);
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
