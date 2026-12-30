// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record `B` at the place of a record `A`. Where a field of `A` lies in `B` with another kind, width
//! or sign, at another place, or not at all, the program builds with a warning until release 0.11, and
//! it is refused where a line that surely runs uses such a field. Where each field of `A` lies in `B`
//! at its place with its type, the value is right, with the same warning.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_build, assert_wrong_program, check};

const TYPES: &str = "enum E { X, Y }\nenum F { R, S, T }\nenum P { Dot, C(i64) }\n\
    struct N { v: i64 }\nstruct M { v: i64 }\nstruct O { w: f64 }\n";

/// `(name, fields of A, fields of B, literal of B)`: some field of `A` is another word in `B`.
const OTHER: &[(&str, &str, &str, &str)] = &[
    ("sign", "x: i32", "x: u32", "x: 7"),
    ("sign_of_64", "x: i64", "x: u64", "x: 7"),
    ("width", "x: i64", "x: i32", "x: 7"),
    ("two_narrow", "x: i64", "x: i32, y: i32", "x: 7, y: 1"),
    ("width_of_a_float", "x: f64", "x: f32", "x: 1.5"),
    ("float_as_number", "x: i64", "x: f64", "x: 1.5"),
    ("number_as_float", "x: f64", "x: i64", "x: 7"),
    ("number_as_bool", "x: bool", "x: u8", "x: 2"),
    ("number_as_enum", "x: E", "x: i64", "x: 7"),
    ("other_enum", "x: E", "x: F", "x: F::T"),
    ("enum_with_parts", "x: i64", "x: P", "x: P::C(7)"),
    ("text", "x: i64", "x: String", "x: \"ab\""),
    (
        "other_place",
        "x: i64, y: i64",
        "y: i64, x: i64",
        "y: 7, x: 1",
    ),
    (
        "other_place_and_more",
        "x: i64",
        "g: f64, x: i64",
        "g: 1.5, x: 7",
    ),
    ("missing", "x: i64, y: i64", "x: i64", "x: 7"),
    ("record_as_float", "x: f64", "x: N", "x: N { v: 7 }"),
    ("inner_record", "x: N", "x: O", "x: O { w: 1.5 }"),
    (
        "elements",
        "x: array<i64>",
        "x: array<String>",
        "x: [\"a\"]",
    ),
    ("length", "x: [i64; 3]", "x: [i64; 2]", "x: [1, 2]"),
];

/// The same for a `B` that `A` reads rightly.
const SAME: &[(&str, &str, &str, &str)] = &[
    ("same", "x: i64, y: f64", "x: i64, y: f64", "x: 7, y: 1.5"),
    (
        "front_part",
        "x: i64",
        "x: i64, y: String",
        "x: 7, y: \"ab\"",
    ),
    ("other_field_name", "x: i64", "z: i64", "z: 7"),
    ("two_spellings", "x: i64", "x: isize", "x: 7"),
    (
        "inner_record",
        "x: i64, r: N",
        "x: i64, r: M",
        "x: 7, r: M { v: 1 }",
    ),
    ("narrow", "x: i32, y: u8", "x: i32, y: u8", "x: 7, y: 1"),
];

/// `(name, declarations, statements)`: `VALUE` is the literal of `B`; nothing reads a field.
const PLACES: &[(&str, &str, &str)] = &[
    (
        "argument",
        "fn f(a: A) -> i64 { return 7; }\n",
        "return f(VALUE);",
    ),
    ("let", "", "let a: A = VALUE; return 7;"),
    ("name", "", "let b: B = VALUE; let a: A = b; return 7;"),
    (
        "result",
        "fn mk() -> A { return VALUE; }\n",
        "let a: A = mk(); return 7;",
    ),
    (
        "field",
        "struct H { a: A }\n",
        "let h: H = H { a: VALUE }; return 7;",
    ),
    ("element", "", "let v: array<A> = [VALUE]; return 7;"),
];

fn program(fields: (&str, &str, &str), place: (&str, &str)) -> String {
    let (a, b, literal) = fields;
    let [decls, body] =
        [place.0, place.1].map(|text| text.replace("VALUE", &format!("B {{ {literal} }}")));
    format!(
        "{TYPES}struct A {{ {a} }}\nstruct B {{ {b} }}\n{decls}fn score() -> i64 {{ {body} }}\n"
    )
}

#[test]
fn a_record_with_another_layout_is_warned_at_each_place() {
    for (name, a, b, literal) in OTHER {
        for (place, decls, body) in PLACES {
            let source = program((a, b, literal), (decls, body));
            let name = format!("layouts_{name}_{place}");
            let (status, log) = check(&format!("{name}_check"), &source, &[]);
            let named = log.contains("`A`") && log.contains("`B`");
            let warned = log.contains("refused from 0.11 on");
            assert!(status == 0 && named && warned, "{name}:\n{log}");
        }
        let (_, decls, body) = PLACES[0];
        let source = program((a, b, literal), (decls, body));
        assert_build(&format!("layouts_{name}"), &source, &[], 7);
    }
}

/// The program gives another value than the field that it names, so it is refused.
#[test]
fn a_record_whose_misread_field_is_used_is_refused() {
    for (row, field) in [
        ("two_narrow", "x"),
        ("other_place", "x"),
        ("other_place_and_more", "x"),
        ("missing", "y"),
    ] {
        let (_, a, b, literal) = OTHER.iter().find(|(name, ..)| *name == row).expect(row);
        let read = format!("fn f(a: A) -> i64 {{ return a.{field}; }}\n");
        let source = program((a, b, literal), (&read, "return f(VALUE);"));
        assert_wrong_program(&format!("layouts_used_{row}"), &source, &[], "E2001");
    }
}

#[test]
fn a_record_with_the_same_layout_builds_with_a_warning() {
    for (name, a, b, literal) in SAME {
        for (place, decls, body) in PLACES {
            let source = program((a, b, literal), (decls, body));
            let name = format!("layouts_same_{name}_{place}");
            let (status, log) = check(&format!("{name}_check"), &source, &[]);
            let warned = log.contains("refused from 0.11 on");
            assert!(status == 0 && warned, "{name}:\n{log}");
        }
        // The first field is read as it was written.
        let read = "fn f(a: A) -> i64 { return a.x as i64; }\n";
        let source = program((a, b, literal), (read, "return f(VALUE);"));
        assert_build(&format!("layouts_same_{name}"), &source, &[], 7);
    }
}

/// A tuple with too few parts for its declared type is read behind its end.
#[test]
fn a_tuple_has_each_part_of_its_type() {
    let make = |value: &str| {
        format!(
            "fn mk() -> (i64, i64, i64) {{ return {value}; }}\n\
             fn score() -> i64 {{ let (a, b, c) = mk(); return a + b + c; }}\n"
        )
    };
    assert_wrong_program("layouts_tuple_short", &make("(1, 2)"), &[], "E2001");
    assert_build("layouts_tuple_right", &make("(1, 2, 4)"), &[], 7);
}

/// The methods of a type take a receiver of that type.
#[test]
fn a_receiver_is_of_the_type_of_its_method() {
    let make = |ty: &str, literal: &str| {
        format!(
            "struct A {{ x: i64 }}\nstruct B {{ y: f64, x: i64 }}\ntrait T {{ fn size(self) -> i64; }}\n\
             impl T for A {{ fn size(self) -> i64 {{ return self.x; }} }}\n\
             fn score() -> i64 {{ let v: {ty} = {literal}; return A.size(v); }}\n"
        )
    };
    let wrong = make("B", "B { y: 1.5, x: 7 }");
    assert_ne!(check("layouts_receiver", &wrong, &[]).0, 0);
    assert_build("layouts_receiver_right", &make("A", "A { x: 7 }"), &[], 7);
}

/// The text names the first field of the declared record that is another word, also of a record in it.
#[test]
fn the_text_names_the_first_field_that_lies_elsewhere() {
    for (row, field) in [
        ("other_place", "A.x"),
        ("missing", "A.y"),
        ("inner_record", "N.v"),
    ] {
        let (_, a, b, literal) = OTHER.iter().find(|(name, ..)| *name == row).expect(row);
        let source = program((a, b, literal), (PLACES[0].1, PLACES[0].2));
        let (_, log) = check(&format!("layouts_field_{row}"), &source, &[]);
        let text = format!("the field `{field}` is not at its place with its type there");
        assert!(log.contains(&text), "{row}:\n{log}");
    }
}

/// The comparison goes to each depth, and a record that holds its own type ends it.
#[test]
fn a_record_deep_in_another_one_is_compared_too() {
    let chain = |name: &str, last: &str| {
        let rows = (0..12).map(|at| format!("struct {name}{at} {{ p: {name}{} }}\n", at + 1));
        format!(
            "{}struct {name}12 {{ x: {last} }}\n",
            rows.collect::<String>()
        )
    };
    let make = |last: &str| {
        format!(
            "{}{}fn f(a: A0) -> i64 {{ return 7; }}\nfn g(b: B0) -> i64 {{ return f(b); }}\n\
             fn score() -> i64 {{ return 7; }}\n",
            chain("A", "i64"),
            chain("B", last)
        )
    };
    let (status, log) = check("layouts_deep_check", &make("f64"), &[]);
    let warned = log.contains("the field `A12.x` is not at its place") && status == 0;
    assert!(warned, "{log}");
    assert_build("layouts_deep", &make("f64"), &[], 7);
    assert_build("layouts_deep_right", &make("i64"), &[], 7);
    let own = "struct L { n: i64, next: L }\nstruct K { n: i64, next: K }\n\
        fn f(l: L) -> i64 { return l.n; }\nfn g(k: K) -> i64 { return f(k); }\n\
        fn score() -> i64 { return 7; }\n";
    assert_build("layouts_of_itself", own, &[], 7);
}
