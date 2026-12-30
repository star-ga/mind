// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value of another kind in a list, a map or a record: a warning where its layout class is the
//! one of the place, E2001 where the two classes are surely two.

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_build, assert_refused, check, eval_passes};

/// `(name, program, score)`: each one is built with a warning and gives its score.
const WARNED: &[(&str, &str, i64)] = &[
    (
        "two_fields_in_another_order",
        r#"struct A { b: i64, s: i64 }
struct B { s: i64, b: i64 }
fn seven(a: A) -> i64 { return 7; }
fn score() -> i64 { return seven(B { s: 10, b: 3 }); }"#,
        7,
    ),
    (
        "tuple_with_a_text_for_a_record",
        r#"struct P { x: i64, name: string }
fn score() -> i64 { let mut v: array<P> = []; v.push((1, "abc")); let p: P = v[0]; return p.x + string_len(p.name); }"#,
        4,
    ),
    (
        "record_for_a_tuple",
        r#"struct P { x: i64, y: i64 }
fn score() -> i64 { let mut v: array<(i64, i64)> = []; v.push(P { x: 1, y: 2 }); let t: (i64, i64) = v[0]; return t.0 + t.1; }"#,
        3,
    ),
    (
        "shared_variant_in_some",
        r#"enum A { Dot, C(i64) }
enum B { Dot, C(i64), Sq(i64) }
fn score() -> i64 { let mut v: array<Option<A>> = []; v.push(Some(B::C(7))); let o: Option<A> = v[0]; return match o { Some(a) => match a { A::Dot => 1, A::C(r) => r }, None => 9 }; }"#,
        7,
    ),
    (
        "field_read_by_its_tag",
        r#"enum S { Dot, C(i64) }
enum F { Dot, R(string) }
struct A { s: S }
struct B { s: F }
fn score() -> i64 { let a: A = B { s: F::R("ab") }; return match a.s { S::Dot => 1, _ => 7 }; }"#,
        7,
    ),
    (
        "other_enum_with_values",
        r#"enum A { X(i64), Y }
enum B { Z, W(i64) }
fn score() -> i64 { let mut v: array<A> = []; v.push(B::W(1)); return 0; }"#,
        0,
    ),
    (
        "shorter_enum_in_a_list_of_records",
        r#"enum A { Dot, C(i64) } enum B { Dot } struct H { a: A } struct G { a: B } fn score() -> i64 { let mut v: array<H> = []; v.push(G { a: B::Dot }); return 3; }"#,
        3,
    ),
    (
        "tuple_with_a_text_by_call",
        r#"fn score() -> i64 { let mut v: array<(i64, i64)> = []; v = vec_push(v, ("a", 2)); let t: (i64, i64) = v[0]; return t.1; }"#,
        2,
    ),
    (
        "tuple_for_a_record_by_call",
        r#"struct P { x: i64, y: i64 }
fn score() -> i64 { let mut v: Vec<P> = vec_new(); v = vec_push(v, (3, 4)); return vec_len(v); }"#,
        1,
    ),
];

/// `(name, program)`: two classes, so each one is refused.
const REFUSED: &[(&str, &str)] = &[
    // A tuple of one part has no record: its value is the part.
    (
        "pair_read_from_a_tuple_of_one",
        r#"fn score() -> i64 { let mut v: array<(i64,)> = []; v.push((43, 7)); let t: (i64,) = v[0]; return t.0; }"#,
    ),
    (
        "record_read_from_a_tuple_of_one",
        r#"struct P { x: i64 }
fn score() -> i64 { let mut v: array<(i64,)> = []; v.push(P { x: 43 }); let t: (i64,) = v[0]; return t.0; }"#,
    ),
    (
        "tuple_of_one_read_as_a_record",
        r#"struct P { x: i64 }
fn score() -> i64 { let mut v: array<P> = []; v.push((5,)); let p: P = v[0]; return p.x; }"#,
    ),
    (
        "tuple_of_one_read_as_a_pair",
        r#"fn score() -> i64 { let mut v: array<(i64, i64)> = []; v.push((1,)); let t: (i64, i64) = v[0]; return t.0; }"#,
    ),
    (
        "plain_enum_for_an_enum_with_values",
        r#"enum A { Dot, C(i64) }
enum B { Dot, E }
fn score() -> i64 { let mut v: array<A> = []; v.push(B::Dot); let a: A = v[0]; return match a { A::Dot => 7, A::C(r) => r }; }"#,
    ),
    (
        "plain_enum_in_a_field_that_is_read",
        r#"enum A { Dot, C(i64) }
enum B { Dot, E }
struct H { a: A }
struct G { a: B }
fn score() -> i64 { let h: H = G { a: B::Dot }; return match h.a { A::Dot => 7, A::C(r) => r }; }"#,
    ),
    (
        "text_for_a_narrow_number_in_a_map",
        r#"fn score() -> i64 { let mut m: map<i64, i32> = {}; m.insert(1, "ab"); return 0; }"#,
    ),
];

#[test]
fn a_value_of_the_class_of_the_place_gets_a_warning() {
    for (name, program, score) in WARNED {
        let (status, log) = check(&format!("class_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(log.contains("and this is"), "{name}:\n{log}");
        assert_build(&format!("class_warned_{name}"), program, &[], *score);
    }
}

/// Own and imported functions of a name of std store what they say, so no print is judged.
const OWN_NAME: &str = r#"fn vec_get(v: array<i64>, i: i64) -> i64 { return string_len(v[i]); }
fn score() -> i64 { let mut v: array<i64> = array<i64>.new(); vec_push(v, "ab"); print(vec_get(v, 0)); return 1; }"#;

const IMPORTED: (&str, &str) = (
    "helper.mind",
    "pub fn map_insert(m: map<i64, i64>, k: i64, s: string) -> i64 { return string_len(s); }\n",
);

const IMPORTED_NAME: &str = r#"import helper;
fn score() -> i64 { let mut m: map<i64, i64> = map<i64, i64>.new(); helper.map_insert(m, 1, "ab"); print(m.get(1)); return 1; }"#;

#[test]
fn a_function_of_the_program_with_a_name_of_std_stores_nothing_for_it() {
    assert_build("class_own_vec_get", OWN_NAME, &[], 1);
    assert_build("class_imported_map_insert", IMPORTED_NAME, &[IMPORTED], 1);
}

/// The print of a text that std put into a list of numbers is refused, with the way to write it.
const PRINTED: &str = r#"fn score() -> i64 { let mut v: array<i64> = []; vec_push(v, "ab"); print(vec_get(v, 0)); return 1; }"#;

/// [`PRINTED`] with what its help says to write.
const DECLARED: &str = r#"fn score() -> i64 { let mut v: array<string> = []; vec_push(v, "ab"); print(vec_get(v, 0)); return 1; }"#;

#[test]
fn a_print_of_a_stored_text_is_refused_and_says_what_to_write() {
    let needles = [
        "E2001",
        "declare the list or the map with `string` elements",
    ];
    assert_refused("class_printed_text", PRINTED, &[], &needles);
    // The build does not print an element that is not held in a name of a written type.
    assert_refused(
        "class_printed_declared",
        DECLARED,
        &[],
        &["lower.print_operand"],
    );
    let named = r#"fn score() -> i64 { let mut v: array<string> = []; v.push("ab"); let s: string = v[0]; print(s); return 1; }"#;
    assert_build("class_printed_named", named, &[], 1);
}

/// A free form of std that stores a text where an `i64` is declared, as a key or through a cast.
const HELD: &[(&str, &str, i64)] = &[
    (
        "key",
        r#"fn score() -> i64 { let mut m: map<i64, i64> = {}; map_insert(m, "7", 1); return map_get(m, 7); }"#,
        0,
    ),
    (
        "cast_value",
        r#"fn score() -> i64 { let mut names: Vec<string> = vec_new(); names = vec_push(names, "abcd"); let s: string = vec_get(names, 0) as string; let mut sizes: Vec<i64> = vec_new(); sizes = vec_push(sizes, s); return string_len(vec_get(sizes, 0)); }"#,
        4,
    ),
    (
        "value_of_a_u64_map",
        r#"fn score() -> i64 { let mut m: map<i64, u64> = {}; m.insert(1, "ab"); return 0; }"#,
        0,
    ),
    (
        "key_of_a_u64_map",
        r#"fn score() -> i64 { let mut m: map<u64, i64> = {}; m.insert("ab", 7); return 0; }"#,
        0,
    ),
    (
        "key_of_a_u64_map_by_a_free_call",
        r#"fn score() -> i64 { let mut m: map<u64, i64> = {}; map_insert(m, "7", 1); return 0; }"#,
        0,
    ),
];

/// A list without a written type.
const UNTYPED: &str = r#"fn score() -> i64 { let mut v = [1, 2]; vec_push(v, "ab"); return 0; }"#;

#[test]
fn a_free_store_of_a_text_where_an_i64_is_declared_is_said_one_time() {
    for (name, program, score) in HELD {
        let (status, log) = check(&format!("class_held_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        let said = log.matches("handle of the text").count();
        assert_eq!(said, 1, "{name}:\n{log}");
        assert_build(&format!("class_held_{name}"), program, &[], *score);
    }
    let (status, log) = check("class_held_check_untyped", UNTYPED, &[]);
    assert_eq!(status, 0, "{log}");
    assert_eq!(log.matches("handle of the text").count(), 1, "{log}");
}

/// A list and a map are two layouts, also in `mindc test`.
#[test]
fn a_list_where_a_map_is_declared_is_refused_in_a_test_run() {
    let program = r#"fn score() -> i64 { let v: array<i64> = [5, 6]; let a: array<map<i64, i64>> = [v]; let m: map<i64, i64> = a[0]; return m.length; }"#;
    let (passed, log) = eval_passes("class_list_for_map_test", program, &[], 2);
    assert!(!passed && log.contains("and this is"), "{log}");
    let (status, log) = check("class_list_for_map", program, &[]);
    assert!(status == 1 && log.contains("E2001"), "{log}");
    assert_refused("class_list_for_map_build", program, &[], &["E2001"]);
}

/// A list in brackets where a map is declared: the two checks name one place, so one report.
#[test]
fn a_list_in_brackets_for_a_map_is_said_one_time() {
    let forms = [
        "let a: array<map<i64, i64>> = [(v)];",
        "let a: array<map<i64, i64>> = [v];",
        "let mut a: array<map<i64, i64>> = []; a.push((v));",
        "let r: R = R { items: [(v)] };",
        "let a: array<map<i64, i64>> = mk(v);",
    ];
    for (at, form) in forms.iter().enumerate() {
        let program = format!(
            "struct R {{ items: array<map<i64, i64>> }}\n\
             fn score() -> i64 {{ let v: array<i64> = [5, 6]; {form} return 0; }}\n"
        );
        let program = match form.contains("mk(") {
            true => format!(
                "fn mk(v: array<i64>) -> array<map<i64, i64>> {{ return [(v)]; }}\n{program}"
            ),
            false => program,
        };
        let (status, log) = check(&format!("class_brackets_{at}"), &program, &[]);
        assert_eq!(status, 1, "{form}:\n{log}");
        assert_eq!(log.matches("E2001").count(), 1, "{form}:\n{log}");
    }
}

/// `(name, program, score)`: a slot of one layout gets a value of another one. Nothing refuses it.
const SLOTS: &[(&str, &str, i64)] = &[
    (
        "option_in_a_tuple_local",
        r#"fn score() -> i64 { let t: (i64, i64) = Some(43); return 3; }"#,
        3,
    ),
    (
        "option_in_a_record_local",
        r#"struct P { x: i64 } fn score() -> i64 { let p: P = Some(1); return 3; }"#,
        3,
    ),
    (
        "record_in_an_option_local",
        r#"struct P { x: i64 } fn score() -> i64 { let o: Option<i64> = P { x: 5 }; return 3; }"#,
        3,
    ),
    (
        "option_as_a_tuple_argument",
        r#"fn f(t: (i64, i64)) -> i64 { return 3; } fn score() -> i64 { return f(Some(43)); }"#,
        3,
    ),
    (
        "option_assigned_to_a_record",
        r#"struct P { x: i64 } fn score() -> i64 { let mut p: P = P { x: 1 }; p = Some(1); return 3; }"#,
        3,
    ),
    (
        "tuple_of_one_for_an_enum_with_values",
        r#"enum A { Dot, C(i64) } fn score() -> i64 { let a: A = (43,); return 3; }"#,
        3,
    ),
    (
        "shorter_enum_in_a_field",
        r#"enum A { Dot, C(i64) } enum B { Dot } struct H { a: A } struct G { a: B } fn score() -> i64 { let h: H = G { a: B::Dot }; return 3; }"#,
        3,
    ),
    (
        "shorter_enum_in_a_nested_record",
        r#"enum A { Dot, C(i64) } enum B { Dot } struct H { a: A } struct G { a: B } struct X { h: H } struct Y { h: G } fn score() -> i64 { let x: X = Y { h: G { a: B::Dot } }; return 3; }"#,
        3,
    ),
    (
        "shorter_enum_in_an_option_field",
        r#"enum A { Dot, C(i64) } enum B { Dot } struct H { a: Option<A> } struct G { a: Option<B> } fn score() -> i64 { let h: H = G { a: Some(B::Dot) }; return 3; }"#,
        3,
    ),
];

#[test]
fn a_slot_of_another_layout_gets_a_warning_also_in_a_test_run() {
    for (name, program, score) in SLOTS {
        let (status, log) = check(&format!("class_slot_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        let said = log.matches("here, and this is").count();
        assert_eq!(said, 1, "{name}:\n{log}");
        let (passed, log) = eval_passes(&format!("class_slot_test_{name}"), program, &[], *score);
        assert!(
            passed && log.contains("here, and this is"),
            "{name}:\n{log}"
        );
        assert_build(&format!("class_slot_{name}"), program, &[], *score);
    }
}

/// A type parameter that one call gives a text and another one a record, stored as a text.
const MIXED: &str = r#"struct P { x: i64 }
fn keep<T>(x: T, text: i64) -> i64 { let mut v: array<string> = []; if text == 1 { v.push(x); return string_len(v[0]); } return 4; }
fn score() -> i64 { return keep("abc", 1) + keep(P { x: 9 }, 0); }"#;

#[test]
fn a_record_that_only_some_calls_give_gets_a_warning() {
    let (status, log) = check("class_mixed_check", MIXED, &[]);
    assert_eq!(status, 0, "{log}");
    assert!(log.contains("and this is"), "{log}");
    // The build does not make a generic function of two such types; the text alone builds.
    let needles = ["lower::unresolved_generic", "`keep`"];
    assert_refused("class_mixed_parameter", MIXED, &[], &needles);
    let text = r#"fn keep(x: string) -> i64 { let mut v: array<string> = []; v.push(x); return string_len(v[0]); }
fn score() -> i64 { return keep("abc") + 4; }"#;
    assert_build("class_text_parameter", text, &[], 7);
}

#[test]
fn a_value_of_another_class_is_refused() {
    for (name, program) in REFUSED {
        let (status, log) = check(&format!("class_refused_check_{name}"), program, &[]);
        assert!(status == 1 && log.contains("E2001"), "{name}:\n{log}");
        assert_refused(&format!("class_refused_{name}"), program, &[], &["E2001"]);
    }
}

/// The result of the function is no list of its element type: `check` and the build refuse it.
/// Known limit: a list in brackets in a tail that holds a local of another type gets no warning
/// but E2032, also where the local has the element type. The form that builds names the list.
#[test]
fn a_local_in_a_list_in_a_tail_is_refused() {
    for (name, decls, ty, local) in [
        (
            "record_for_a_result",
            "struct P { x: i64, y: i64 }",
            "Result<i64, i64>",
            "let p: P = P { x: 1, y: 2 }; [p]",
        ),
        (
            "result_for_a_tuple",
            "",
            "(i64, i64)",
            "let r: Result<i64, i64> = Ok(5); [r]",
        ),
        (
            "record_for_an_option",
            "struct P { x: i64 }",
            "Option<i64>",
            "let p: P = P { x: 1 }; [p]",
        ),
        (
            "tuple_for_a_tuple",
            "",
            "(i64, i64)",
            "let t: (i64, i64) = (5, 5); [t]",
        ),
    ] {
        let program = format!(
            "{decls}\nfn rows() -> array<{ty}> {{ {local} }}\n\
             fn score() -> i64 {{ let v = rows(); return v.length; }}"
        );
        let (status, log) = check(&format!("class_tail_check_{name}"), &program, &[]);
        assert!(status == 1 && log.contains("E2032"), "{name}:\n{log}");
        assert_refused(&format!("class_tail_{name}"), &program, &[], &["E2032"]);
    }
    let program = "fn rows() -> array<(i64, i64)> { let t: (i64, i64) = (5, 5); \
        let out: array<(i64, i64)> = [t]; out }\n\
        fn score() -> i64 { let v = rows(); return v.length; }";
    assert_build("class_tail_named", program, &[], 1);
}
