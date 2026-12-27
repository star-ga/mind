// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Programs that give a record of another layout to a place of a declared record. Each one was
//! built with a warning. Some of them read a wrong word, and others read only the fields that stand
//! at their place, or none: the value is right only as long as nobody reads the wrong field, and a
//! record of the wrong type is a fault of the program. So each one is refused.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::assert_wrong_program;

/// `(name, program)`.
const PROGRAMS: &[(&str, &str)] = &[
    (
        "record_layout_right_a_float_of_another_width",
        r#"struct A { x: f64, n: i64 }
struct B { x: f32, n: i64 }
fn score() -> i64 { let a: A = B { x: 1.5, n: 7 }; if a.x == 1.5 { return a.n; } return 9; }"#,
    ),
    (
        "record_layout_right_an_enum_with_parts_in_an_i64_field",
        r#"enum S { Dot, C(i64) }
struct A { e: i64 }
struct B { e: S }
fn show(s: S) -> i64 { return match s { S::Dot => 1, S::C(r) => r }; }
fn score() -> i64 { let a: A = B { e: S::C(7) }; return show(a.e); }"#,
    ),
    (
        "record_layout_a_read_that_nothing_uses",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn score() -> i64 { let a: A = B { y: 7.5, x: 4 }; let s: i64 = a.x; return 7; }"#,
    ),
    (
        "record_layout_narrow_field_of_a_wide_record",
        r#"struct A { x: i32, k: i64 }
struct B { x: i64, k: i64 }
fn score() -> i64 { let a: A = B { x: 0, k: 7 }; return 7; }"#,
    ),
    (
        "record_layout_narrow_alias_field_of_a_wide_record",
        r#"type Id = i32;
struct A { x: Id, k: i64 }
struct B { x: i64, k: i64 }
fn score() -> i64 { let a: A = B { x: 0, k: 7 }; return 7; }"#,
    ),
    (
        "record_layout_wide_field_of_a_narrow_record",
        r#"struct A { x: i64, k: i64 }
struct B { x: i32, k: i64 }
fn score() -> i64 { let a: A = B { x: 0, k: 7 }; return 7; }"#,
    ),
    (
        "record_layout_text_of_a_number",
        r#"struct A { x: string, k: i64 }
struct B { x: i64, k: i64 }
fn score() -> i64 { let a: A = B { x: 0, k: 7 }; return a.k; }"#,
    ),
    (
        "record_layout_record_of_a_number",
        r#"struct N { v: i64 }
struct A { x: N, k: i64 }
struct B { x: i64, k: i64 }
fn f(a: A) -> i64 { return a.k; }
fn score() -> i64 { return f(B { x: 0, k: 7 }); }"#,
    ),
    (
        "record_layout_number_of_a_record",
        r#"struct N { v: i64 }
struct A { x: i64, k: i64 }
struct B { x: N, k: i64 }
fn score() -> i64 { let a: A = B { x: N { v: 1 }, k: 7 }; return a.k; }"#,
    ),
    (
        "record_layout_float_of_a_number",
        r#"struct A { y: f64, k: i64 }
struct B { y: i64, k: i64 }
struct H { a: A }
fn score() -> i64 { let h: H = H { a: B { y: 1, k: 7 } }; return h.a.k; }"#,
    ),
    (
        "record_layout_one_field_less",
        r#"struct A { k: i64, y: i64 }
struct B { k: i64 }
fn score() -> i64 { let a: A = B { k: 7 }; return a.k; }"#,
    ),
    (
        "record_layout_another_value_reads",
        r#"struct A { k: i64, name: string }
struct B { k: i64, n: i64 }
fn size(a: A) -> i64 { return string_len(a.name); }
fn key(a: A) -> i64 { return a.k; }
fn score() -> i64 { return key(B { k: 4, n: 0 }) + size(A { k: 1, name: "abc" }); }"#,
    ),
    (
        "record_layout_tagged_list",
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
        "record_layout_argument_that_is_read",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn f(a: A) -> i64 { let got: i64 = a.x; return 7; }
fn score() -> i64 { return f(B { y: 7.5, x: 4 }); }"#,
    ),
    (
        "record_layout_field_of_a_literal",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
struct H { a: A }
fn score() -> i64 { let h: H = H { a: B { y: 7.5, x: 4 } }; let got: i64 = h.a.x; return 7; }"#,
    ),
    (
        "record_layout_assigned_field",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
struct H { a: A }
fn score() -> i64 { let mut h: H = H { a: A { x: 1 } }; h.a = B { y: 7.5, x: 4 }; let got: i64 = h.a.x; return 7; }"#,
    ),
    (
        "record_layout_result_of_a_function",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn mk() -> A { return B { y: 7.5, x: 4 }; }
fn score() -> i64 { let a: A = mk(); let got: i64 = a.x; return 7; }"#,
    ),
    (
        "record_layout_tail_of_a_function",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn mk() -> A { let b: B = B { y: 7.5, x: 4 }; b }
fn score() -> i64 { let a: A = mk(); let got: i64 = a.x; return 7; }"#,
    ),
    (
        "record_layout_read_in_a_branch",
        r#"struct A { x: i64, k: i64 }
struct B { y: f64, k: i64 }
fn score() -> i64 { let a: A = B { y: 7.5, k: 7 }; if a.k == 0 { return a.x; } return 7; }"#,
    ),
    (
        "record_layout_assigned_again_before_the_read",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
fn score() -> i64 { let mut a: A = B { y: 7.5, x: 4 }; a = A { x: 7 }; return a.x; }"#,
    ),
    (
        "record_layout_handle_of_a_text_in_an_i64",
        r#"struct A { x: i64, k: i64 }
struct B { x: string, k: i64 }
fn score() -> i64 { let a: A = B { x: "ab", k: 7 }; let held: i64 = a.x; return a.k; }"#,
    ),
    (
        "record_layout_in_a_list",
        r#"struct A { x: string, k: i64 }
struct B { x: i64, k: i64 }
fn score() -> i64 { let mut v: array<A> = []; v.push(B { x: 0, k: 7 }); let a: A = v[0]; return a.k; }"#,
    ),
    (
        "record_layout_record_in_a_list",
        r#"struct A { x: i64 }
struct B { y: f64, z: i64 }
fn score() -> i64 { let mut v: array<A> = []; v.push(B { y: 7.5, z: 2 }); return 7; }"#,
    ),
    (
        "record_layout_vec_call",
        r#"struct A { x: i64 }
struct B { y: f64, z: i64 }
fn score() -> i64 { let mut v: Vec<A> = vec_new(); v = vec_push(v, B { y: 7.5, z: 2 }); return 7; }"#,
    ),
    (
        "record_layout_two_floats_of_other_widths",
        r#"struct A { x: f64, y: f64 }
struct B { y: f32, x: f32 }
fn score() -> i64 { let a: A = B { y: 3.0, x: 4.0 }; return 7; }"#,
    ),
    (
        "record_layout_a_zero_read_as_a_text",
        r#"struct A { x: string, k: i64 }
struct B { x: i64, k: i64 }
fn keep(s: string) -> i64 { return 7; }
fn score() -> i64 { let a: A = B { x: 0, k: 7 }; return keep(a.x); }"#,
    ),
    (
        "record_layout_a_variant_that_both_enums_have",
        r#"enum E1 { Dot, C(i64) }
enum E2 { Dot, C(i64), Sq(i64) }
struct A { e: E1 }
struct B { e: E2 }
fn score() -> i64 { let a: A = B { e: E2::C(7) }; return match a.e { E1::Dot => 1, E1::C(r) => r }; }"#,
    ),
    (
        "record_layout_a_variant_that_both_enums_have_in_a_field",
        r#"enum S { Dot, C(i64) }
enum F { Dot, R(string) }
struct A { s: S }
struct B { s: F }
fn score() -> i64 { let a: A = B { s: F::Dot }; return match a.s { S::Dot => 7, S::C(r) => r }; }"#,
    ),
    (
        "layout_class_two_fields_in_another_order",
        r#"struct A { b: i64, s: i64 }
struct B { s: i64, b: i64 }
fn seven(a: A) -> i64 { return 7; }
fn score() -> i64 { return seven(B { s: 10, b: 3 }); }"#,
    ),
    (
        "layout_class_field_read_by_its_tag",
        r#"enum S { Dot, C(i64) }
enum F { Dot, R(string) }
struct A { s: S }
struct B { s: F }
fn score() -> i64 { let a: A = B { s: F::R("ab") }; return match a.s { S::Dot => 1, _ => 7 }; }"#,
    ),
    (
        "layout_class_shorter_enum_in_a_list_of_records",
        r#"enum A { Dot, C(i64) } enum B { Dot } struct H { a: A } struct G { a: B } fn score() -> i64 { let mut v: array<H> = []; v.push(G { a: B::Dot }); return 3; }"#,
    ),
    (
        "layout_class_shorter_enum_in_a_field",
        r#"enum A { Dot, C(i64) } enum B { Dot } struct H { a: A } struct G { a: B } fn score() -> i64 { let h: H = G { a: B::Dot }; return 3; }"#,
    ),
    (
        "layout_class_shorter_enum_in_a_nested_record",
        r#"enum A { Dot, C(i64) } enum B { Dot } struct H { a: A } struct G { a: B } struct X { h: H } struct Y { h: G } fn score() -> i64 { let x: X = Y { h: G { a: B::Dot } }; return 3; }"#,
    ),
    (
        "layout_class_shorter_enum_in_an_option_field",
        r#"enum A { Dot, C(i64) } enum B { Dot } struct H { a: Option<A> } struct G { a: Option<B> } fn score() -> i64 { let h: H = G { a: Some(B::Dot) }; return 3; }"#,
    ),
    (
        "record_known_limits_field_of_a_literal",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
struct H { a: A }
fn score() -> i64 { let h: H = H { a: B { y: 7.5, x: 4 } }; return h.a.x; }"#,
    ),
    (
        "record_known_limits_assigned_field",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
struct H { a: A }
fn score() -> i64 { let mut h: H = H { a: A { x: 1 } }; h.a = B { y: 7.5, x: 4 }; return h.a.x; }"#,
    ),
    (
        "record_known_limits_second_name",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
struct H { a: A }
fn score() -> i64 { let a: A = B { y: 7.5, x: 4 }; let got: i64 = a.x; return got; }"#,
    ),
    (
        "record_known_limits_second_name_of_an_argument",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
struct H { a: A }
fn f(a: A) -> i64 { let got: i64 = a.x; return got; }
fn score() -> i64 { return f(B { y: 7.5, x: 4 }); }"#,
    ),
    (
        "record_known_limits_second_name_of_a_result",
        r#"struct A { x: i64 }
struct B { y: f64, x: i64 }
struct H { a: A }
fn mk() -> A { return B { y: 7.5, x: 4 }; }
fn score() -> i64 { let a: A = mk(); let got: i64 = a.x; return got; }"#,
    ),
    (
        "value_layout_tuple_field",
        r#"struct N { v: i64 }
struct M { v: i64 }
struct A { p: (N, i32) }
struct B { p: (M, i64) }
fn score() -> i64 { let a: A = B { p: (M { v: 6 }, 1) }; let t: (N, i32) = a.p; let n: N = t.0; return n.v; }"#,
    ),
    (
        "value_layout_other_integer_type",
        r#"struct N { v: i64 }
struct M { v: i64 }
struct A { x: i64 }
struct B { x: i32 }
fn score() -> i64 { let mut v: array<A> = []; v.push(B { x: 4 }); let a: A = v[0]; return a.x; }"#,
    ),
];

#[test]
fn a_record_of_another_layout_is_refused_whatever_is_read_of_it() {
    for (name, program) in PROGRAMS {
        assert_wrong_program(&format!("other_{name}"), program, &[], "E2001");
    }
}

/// The record goes to a function of another module, or into a list of its record.
#[test]
fn a_record_of_another_layout_is_refused_for_a_type_of_a_module() {
    let base = "pub struct S { pub a: i64 }\npub fn seven(s: S) -> i64 { return 7; }";
    for (name, record, body) in [
        ("argument", "a: f64", "return base.seven(T { a: 7.5 });"),
        (
            "element",
            "a: i32",
            "let mut v: array<base.S> = []; v.push(T { a: 7 }); return 7;",
        ),
    ] {
        let program =
            format!("import base;\nstruct T {{ {record} }}\nfn score() -> i64 {{ {body} }}");
        let name = format!("other_module_{name}");
        assert_wrong_program(&name, &program, &[("base", base)], "E2001");
    }
}
