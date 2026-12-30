// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value stored into a collection: a record is judged by the layout of its declaration, of this
//! module or of another, and an own enum named `Option` or `Result` stands where the written type
//! names that name.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_both, assert_build, assert_refused, check};

/// A module with two records of different layouts.
const STORE: &[(&str, &str)] = &[(
    "store",
    r#"pub struct P { x: i64 }
pub struct B { s: string, n: i64 }
pub fn mk(n: i64) -> P { return P { x: n }; }"#,
)];

#[test]
fn a_record_of_another_module_and_layout_gets_a_warning() {
    for (name, program) in [
        (
            "two_of_the_module",
            r#"import store;
fn score() -> i64 {
    let mut v: array<P> = [];
    v.push(B { s: "abc", n: 4 });
    let p: P = v[0];
    return string_len(p.x);
}"#,
        ),
        (
            "own_of_the_same_name",
            r#"import store;
struct P { s: string, n: i64 }
fn score() -> i64 {
    let mut v: array<store.P> = [];
    v.push(P { s: "abc", n: 4 });
    let p: store.P = v[0];
    return string_len(p.x);
}"#,
        ),
    ] {
        let (status, log) = check(&format!("stored_check_{name}"), program, STORE);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(log.contains("and this is"), "{name}:\n{log}");
        assert_build(&format!("stored_{name}"), program, STORE, 3);
    }
}

#[test]
fn a_record_of_another_module_and_one_layout_stays() {
    for (name, program) in [
        (
            "bare_name",
            r#"import store;
fn score() -> i64 {
    let mut v: array<P> = [];
    v.push(mk(7));
    let p: P = v[0];
    return p.x;
}"#,
        ),
        (
            "other_field_name",
            r#"import store;
struct Own { u: i32 }
fn score() -> i64 {
    let mut v: array<P> = [];
    v.push(Own { u: 7 });
    let p: P = v[0];
    return p.x;
}"#,
        ),
        (
            "other_field_name_of_64_bits",
            r#"import store;
struct Own { u: i64 }
fn score() -> i64 {
    let mut v: array<P> = [];
    v.push(Own { u: 7 });
    let p: P = v[0];
    return p.x;
}"#,
        ),
    ] {
        assert_build(&format!("stored_{name}"), program, STORE, 7);
    }
}

#[test]
fn a_number_in_a_tuple_part_of_an_element_is_refused() {
    for (name, program, code) in [
        (
            "record_part",
            r#"struct P { x: i64 }
fn score() -> i64 {
    let mut v: array<(P, i64)> = [];
    v.push((43, 1));
    return 0;
}"#,
            "E2001",
        ),
        (
            "text_part",
            r#"fn score() -> i64 {
    let mut v: array<(string, i64)> = [];
    v.push((43, 1));
    return 0;
}"#,
            "E2001",
        ),
    ] {
        assert_refused(&format!("stored_{name}"), program, &[], &[code]);
    }
    assert_both(
        "stored_right_parts",
        r#"struct P { x: i64 }
fn score() -> i64 {
    let mut v: array<(P, i64)> = [];
    v.push((P { x: 4 }, 3));
    let t: (P, i64) = v[0];
    let p: P = t.0;
    return p.x * 10 + t.1;
}"#,
        &[],
        43,
    );
}

#[test]
fn a_named_mark_in_a_list_of_records_stays() {
    assert_build(
        "stored_named_mark",
        r#"const NONE: i64 = 9223372036854775807;
struct P { x: i64 }
fn score() -> i64 {
    let mut v: array<P> = [];
    v.push(NONE);
    v.push(P { x: 4 });
    let mut n: i64 = 0;
    let p: P = v[0];
    if p as i64 == NONE { n = n + 1; }
    return n;
}"#,
        &[],
        1,
    );
}

#[test]
fn an_own_option_or_result_stays() {
    assert_both(
        "own_option_push",
        r#"enum Option { None, Some(i64) }
fn score() -> i64 {
    let mut v: array<Option<i64>> = [];
    v.push(Option::Some(3));
    let o: Option<i64> = v[0];
    return match o { Option::Some(x) => x, Option::None => 9 };
}"#,
        &[],
        3,
    );
    assert_both(
        "own_option_literal",
        r#"enum Option { None, Some(i64) }
fn score() -> i64 {
    let v: array<Option<i64>> = [Some(3), None];
    let o: Option<i64> = v[0];
    return match o { Some(x) => x, None => 9 };
}"#,
        &[],
        3,
    );
    // `mindc test` does not give this value: the executable is the judge.
    assert_build(
        "own_option_map",
        r#"enum Option { None, Some(i64) }
fn score() -> i64 {
    let mut m: map<i64, Option<i64>> = {};
    m.insert(1, Option::Some(3));
    let o: Option<i64> = m.get(1);
    return match o { Option::Some(x) => x, Option::None => 9 };
}"#,
        &[],
        3,
    );
    assert_both(
        "own_result_push",
        r#"enum Result { Ok(i64), Err(i64) }
fn score() -> i64 {
    let mut v: array<Result<i64, i64>> = [];
    v.push(Result::Err(4));
    let r: Result<i64, i64> = v[0];
    return match r { Result::Ok(x) => x, Result::Err(e) => e + 10 };
}"#,
        &[],
        14,
    );
}

/// `(name, program)`: each one stores a value of another kind that no line reads. It is built, with
/// a warning, and gives 0.
const OTHER_KIND: &[(&str, &str)] = &[
    (
        "number_in_some_of_a_record",
        r#"struct P { x: i64 }
fn score() -> i64 { let mut v: array<Option<P>> = []; v.push(Some(43)); return 0; }"#,
    ),
    (
        "number_in_ok_of_a_text",
        r#"fn score() -> i64 { let mut v: array<Result<string, i64>> = []; v.push(Ok(43)); return 0; }"#,
    ),
    (
        "text_in_some_of_a_narrow_number",
        r#"fn score() -> i64 { let mut v: array<Option<u8>> = []; v.push(Some("ab")); return 0; }"#,
    ),
    (
        "text_in_err_of_a_bool",
        r#"fn score() -> i64 { let v: array<Result<i64, bool>> = [Err("ab")]; return 0; }"#,
    ),
    (
        "text_for_a_bool",
        r#"fn score() -> i64 { let mut v: array<bool> = []; v.push("ab"); return 0; }"#,
    ),
    (
        "text_for_a_bool_value",
        r#"fn score() -> i64 { let mut m: map<i64, bool> = {}; m.insert(1, ""); return 0; }"#,
    ),
    (
        "text_by_a_call_of_std",
        r#"fn score() -> i64 { let mut v: Vec<bool> = vec_new(); v = vec_push(v, "ab"); return 0; }"#,
    ),
    (
        "list_name_for_a_text",
        r#"fn score() -> i64 { let a: array<i64> = [65, 66]; let mut v: array<string> = []; v.push(a); return 0; }"#,
    ),
    (
        "row_of_a_loop",
        r#"fn score() -> i64 { let rows: array<array<(i64,)>> = [[(1,)]]; for row in rows { row.push(Some(43)); } return 0; }"#,
    ),
    (
        "text_row_of_a_loop",
        r#"fn score() -> i64 { let rows: array<array<string>> = [["a"]]; for row in rows { row.push(3); } return 0; }"#,
    ),
];

/// `(name, program, score)`: each one is right and stays so.
const SAME_KIND: &[(&str, &str, i64)] = &[
    (
        "record_in_a_list",
        r#"struct P { x: i64 }
fn score() -> i64 { let mut v: array<P> = []; v.push(P { x: 4 }); let p: P = v[0]; return p.x; }"#,
        4,
    ),
    (
        "record_in_some",
        r#"struct P { x: i64 }
fn x_of(p: P) -> i64 { return p.x; }
fn score() -> i64 { let mut v: array<Option<P>> = []; v.push(Some(P { x: 4 })); let o: Option<P> = v[0]; return match o { Some(p) => x_of(p), None => 9 }; }"#,
        4,
    ),
    (
        "null_in_some_of_a_record",
        r#"struct P { x: i64 }
fn score() -> i64 { let mut v: array<Option<P>> = []; v.push(Some(0)); v.push(None); return v.length; }"#,
        2,
    ),
    (
        "text_in_some",
        r#"fn score() -> i64 { let mut v: array<Option<string>> = []; v.push(Some("ab")); v.push(None); return v.length; }"#,
        2,
    ),
    (
        "number_in_err",
        r#"fn score() -> i64 { let v: array<Result<string, i64>> = [Ok("ab"), Err(3)]; return v.length; }"#,
        2,
    ),
    (
        "bools",
        r#"fn score() -> i64 { let mut v: array<bool> = []; v.push(true); v.push(1 == 2); return v.length; }"#,
        2,
    ),
    (
        "number_by_a_call_of_std",
        r#"fn score() -> i64 { let mut v: Vec<i64> = vec_new(); v = vec_push(v, 5); return vec_get(v, 0); }"#,
        5,
    ),
    (
        "text_name_for_a_text",
        r#"fn score() -> i64 { let s: string = "ab"; let mut v: array<string> = []; v.push(s); return v.length; }"#,
        1,
    ),
    (
        "number_name_for_a_text",
        r#"fn score() -> i64 { let h: i64 = 0; let mut v: array<string> = []; v.push(h); return v.length; }"#,
        1,
    ),
    (
        "list_name_for_a_list",
        r#"fn score() -> i64 { let a: array<i64> = [65, 66]; let mut v: array<array<i64>> = []; v.push(a); let b: array<i64> = v[0]; return b[1]; }"#,
        66,
    ),
    (
        "rows_read",
        r#"fn score() -> i64 { let rows: array<array<i64>> = [[1, 2], [3]]; let mut n: i64 = 0; for row in rows { n = n + row.length; } return n; }"#,
        3,
    ),
    (
        "row_of_a_loop_grows",
        r#"fn score() -> i64 { let rows: array<array<(i64,)>> = [[(1,)]]; let mut n: i64 = 0; for row in rows { row.push((5,)); n = n + row.length; } return n; }"#,
        2,
    ),
];

#[test]
fn a_value_of_another_kind_that_no_line_reads_gets_a_warning() {
    for (name, program) in OTHER_KIND {
        let (status, log) = check(&format!("stored_kind_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(log.contains("and this is"), "{name}:\n{log}");
        assert_build(&format!("stored_kind_{name}"), program, &[], 0);
    }
}

/// `(name, program, score)`: an `i64` holds the handle of a text, and the text is read by it.
const HANDLES: &[(&str, &str, i64)] = &[
    (
        "in_some",
        r#"fn score() -> i64 { let mut v: array<Option<i64>> = []; v.push(Some("abc")); let o: Option<i64> = v[0]; return match o { Some(h) => string_len(h), None => 9 }; }"#,
        3,
    ),
    (
        "in_err",
        r#"fn score() -> i64 { let v: array<Result<i64, i64>> = [Err("ab")]; let r: Result<i64, i64> = v[0]; return match r { Ok(n) => 9, Err(h) => string_len(h) }; }"#,
        2,
    ),
    (
        "by_a_call_of_std",
        r#"fn score() -> i64 { let mut v: Vec<i64> = vec_new(); v = vec_push(v, "abcd"); return string_len(vec_get(v, 0)); }"#,
        4,
    ),
];

#[test]
fn a_text_that_a_number_of_64_bits_holds_warns_and_is_read() {
    for (name, program, score) in HANDLES {
        let (status, log) = check(&format!("stored_handle_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(log.contains("and this is a string"), "{name}:\n{log}");
        assert_build(&format!("stored_handle_{name}"), program, &[], *score);
    }
}

/// The build does not read a field of a record out of an `Option` in a list: it refuses by name.
/// `check` accepts the program. The form that builds is `record_in_a_list` of `SAME_KIND`.
#[test]
fn a_record_in_an_option_in_a_list_is_refused_by_the_build() {
    let program = r#"struct P { x: i64 }
fn score() -> i64 { let mut v: array<Option<P>> = []; v.push(Some(P { x: 4 })); let o: Option<P> = v[0]; return match o { Some(p) => p.x, None => 9 }; }"#;
    let needles = [
        "[E6009]",
        "unsupported lowering operation `struct field read`",
    ];
    assert_refused("stored_record_in_some", program, &[], &needles);
}

#[test]
fn a_value_of_the_declared_kind_stays() {
    for (name, program, score) in SAME_KIND {
        assert_build(&format!("stored_same_{name}"), program, &[], *score);
    }
}

/// A constant list that is written with no type is a tensor value, so `push` does not take it: the
/// check warns and the build stops. With a written type it builds (`list_name_for_a_text`).
#[test]
fn a_list_without_a_type_for_a_text_stops_the_build() {
    let program = r#"fn score() -> i64 { let a = [65, 66]; let mut v: array<string> = []; v.push(a); return 0; }"#;
    let (status, log) = check("stored_untyped_list_check", program, &[]);
    assert_eq!(status, 0, "{log}");
    assert!(log.contains("and this is"), "{log}");
    let needle = "non-i64 argument to call `vec_push`";
    assert_refused("stored_untyped_list", program, &[], &[needle]);
}
