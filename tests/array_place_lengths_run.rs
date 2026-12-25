// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The types that the walks over fixed arrays give a name, and the length of a fixed array as a
//! part of its type: the right value on the build and in `mindc test`, or a refusal with a place.
//! A name that takes a shorter array is judged by what the program does with it.

#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;

use common::project_parity::{assert_both, assert_refused, check, eval_passes};

const BOUND: &str = r#"struct S { a: [i64; 2], b: i64 }
enum Opt { Some(i64), None }
fn f(v: f64, o: Opt) -> i64 { match o { Opt::Some(v) => { let s = S { a: [v, 1], b: 3 }; s.a[0] } Opt::None => 0 } }
fn score() -> i64 { return f(1.5, Opt::Some(5)); }
"#;

const BOUND_FLOAT: &str = r#"struct S { a: [i64; 2], b: i64 }
enum Opt { Some(f64), None }
fn f(v: i64, o: Opt) -> i64 { match o { Opt::Some(v) => { let s = S { a: [v, 1], b: 3 }; s.a[0] } Opt::None => 0 } }
fn score() -> i64 { return f(1, Opt::Some(1.5)); }
"#;

const WIDENED: &str = r#"struct S { a: [i64; 2], b: i64 }
fn score() -> i64 { let mut x: i64 = 1; let y: i32 = 7; x = y; let s = S { a: [x, 2], b: 3 }; return s.a[0]; }
"#;

const TURNED_FLOAT: &str = r#"struct S { a: [i64; 2], b: i64 }
fn score() -> i64 { let mut x = 1; x = 2.5; let s = S { a: [x, 2], b: 3 }; return s.a[0]; }
"#;

const FIELDS: &str = r#"type W = [f64; 3]
struct S { a: W, b: [i64; 2], n: [f64; 2] }
struct Z { a: [f64; 0], tail: i64 }
fn score() -> i64 {
    let s = S { a: [1.0, 2.0, 3.0], b: [1, 2], n: [1, 2] };
    let z = Z { a: [], tail: 0 };
    return (s.a[2] + s.n[1]) as i64 + s.b[0] + z.tail;
}
"#;

const SHORT_FIELD: &str = r#"struct S { a: [f64; 3], b: f64 }
fn score() -> i64 { let s = S { a: [1.0, 2.0], b: 3.5 }; return s.a[2] as i64; }
"#;

const LONG_FIELD: &str = r#"type W = [f64; 1]
struct S { a: W, b: f64 }
fn score() -> i64 { let s = S { a: [1.0, 2.0], b: 3.5 }; return s.a[0] as i64; }
"#;

const SAME_LENGTHS: &str = r#"type W = [i64; 3]
fn third(a: [i64; 3]) -> i64 { return a[2]; }
fn score() -> i64 {
    let b: [i64; 3] = [1, 2, 3];
    let w: W = b;
    let a: [i64; 3] = w;
    let z: [i64; 0] = [];
    let y: [i64; 0] = z;
    let mut r: [i64; 2] = [1, 2];
    r = [4, 5, 6];
    let grown: [i64; 3] = r;
    let longer: [i64; 2] = b;
    return third(a) + grown[2] + longer[1] * 8 + third(w);
}
"#;

const LET: &str = r#"fn score() -> i64 { let b: [i64; 2] = [1, 2]; let a: [i64; 3] = b; return a[2]; }
"#;

const ARGUMENT: &str = r#"fn third(a: [i64; 3]) -> i64 { return a[0]; }
fn score() -> i64 { let b: [i64; 2] = [1, 2]; return third(b); }
"#;

const RETURNED: &str = r#"fn three() -> [i64; 3] { let b: [i64; 2] = [1, 2]; return b; }
fn score() -> i64 { let a = three(); return a[0]; }
"#;

const ASSIGNED: &str = r#"fn score() -> i64 { let b: [i64; 2] = [1, 2]; let mut a: [i64; 3] = [0, 0, 0]; a = b; return a[0]; }
"#;

const STORED: &str = r#"struct S { a: [i64; 3] }
fn score() -> i64 { let b: [i64; 2] = [1, 2]; let mut s = S { a: [0, 0, 0] }; s.a = b; return s.a[0]; }
"#;

const NESTED: &str = r#"fn score() -> i64 { let b: [i64; 2] = [1, 2]; let a: [[i64; 3]; 1] = [b]; return 0; }
"#;

const INTEGERS: &str = r#"fn score() -> i64 { let a: [i64; 3] = [1, 2, 3]; return a[2]; }
"#;

const ONE_FLOAT: &str = r#"fn score() -> i64 { let a: [i64; 3] = [1, 2, 3.5]; return a[2]; }
"#;

const TWO_MODULES: &str = r#"module a {
    enum E { P, Q }
    pub fn fa() -> i64 { match E::Q { E::P => 1, E::Q => 2 } }
}
module b {
    enum E { Q, P }
    pub fn fb() -> i64 { match E::Q { E::P => 1, E::Q => 2 } }
    pub fn fc() -> i64 { E::Q as i64 }
}
fn score() -> i64 { return fa() * 100 + fb() * 10 + fc(); }
"#;

const VARIANTS: &str = r#"enum C { R, G, B }
enum D { X = 7, Y }
fn pick() -> C { return C::B; }
fn score() -> i64 {
    let c: C = C::G;
    let held = pick();
    let d = D::Y;
    return (C::B as i64) + (c as i64) * 10 + (held as i64) + (D::X as i64) + (d as i64) + (C::R as i64) + 5;
}
"#;

const OTHER_FUNCTION: &str = r#"fn g() -> i64 { let mut b: i64 = 0; b = 1; return b; }
fn score() -> i64 { let b: [i64; 2] = [1, 2]; let a: [i64; 3] = b; return a[2]; }
"#;

const RESULT_ARGUMENT: &str = r#"fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }
fn third(a: [i64; 3]) -> i64 { return a[0]; }
fn score() -> i64 { return third(two()); }
"#;

const RESULT_LET: &str = r#"fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }
fn third(a: [i64; 3]) -> i64 { return a[0]; }
fn score() -> i64 { let a: [i64; 3] = two(); return a[2]; }
"#;

const OF_FIELD: &str = r#"fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }
fn third(a: [i64; 3]) -> i64 { return a[0]; }
struct S { a: [i64; 2] }
fn score() -> i64 { let s = S { a: [1, 2] }; return third(s.a); }
"#;

const OF_ELEMENT: &str = r#"fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }
fn third(a: [i64; 3]) -> i64 { return a[0]; }
fn score() -> i64 { let m: [[i64; 2]; 1] = [[1, 2]]; return third(m[0]); }
"#;

const BRANCH_VALUE: &str = r#"fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }
fn third(a: [i64; 3]) -> i64 { return a[0]; }
fn score() -> i64 { let a: [i64; 3] = if 1 > 0 { two() } else { [1, 2, 3] }; return a[0]; }
"#;

const TUPLE_PART: &str = r#"fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }
fn third(a: [i64; 3]) -> i64 { return a[0]; }
fn score() -> i64 { let t = (two(), 1); return third(t.0); }
"#;

const WHOLE_TUPLE: &str = r#"fn pair() -> ([i64; 2], i64) { let b: [i64; 2] = [1, 2]; return (b, 1); }
fn score() -> i64 { let q: ([i64; 3], i64) = pair(); return q.1; }
"#;

const OF_RETURN: &str = r#"fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }
fn third(a: [i64; 3]) -> i64 { return a[0]; }
fn three() -> [i64; 3] { return two(); }
fn score() -> i64 { let a = three(); return a[0]; }
"#;

const SAME_BY_EACH_FORM: &str = r#"type W = [i64; 3]
struct S { a: [i64; 3] }
fn tri() -> [i64; 3] { let b: [i64; 3] = [1, 2, 3]; return b; }
fn third(a: [i64; 3]) -> i64 { return a[2]; }
fn back() -> [i64; 3] { return tri(); }
fn score() -> i64 {
    let a: W = tri();
    let s = S { a: [1, 2, 3] };
    let c: [i64; 3] = if a[0] > 0 { tri() } else { [1, 2, 3] };
    let d: [i64; 3] = match a[0] { 1 => tri(), _ => [1, 2, 3] };
    let r = back();
    return third(tri()) + third(a) + third(s.a) + c[2] + d[2] + r[2];
}
"#;

/// An element and a tuple part of the same length. The build does not make these two forms yet.
const SAME_PARTS: &str = r#"fn third(a: [i64; 3]) -> i64 { return a[2]; }
fn score() -> i64 {
    let m: [[i64; 3]; 1] = [[1, 2, 3]];
    let t: ([i64; 3], i64) = ([1, 2, 3], 1);
    return third(m[0]) + third(t.0);
}
"#;

const INDEX_INSIDE: &str = r#"fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }
fn score() -> i64 { let a: [i64; 3] = two(); return a[0]; }
"#;

const COMPUTED_INDEX: &str = r#"fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }
fn score() -> i64 { let a: [i64; 3] = two(); let mut i = 1; return a[i]; }
"#;

const NAME_PASSED_ON: &str = r#"fn two() -> [i64; 2] { let b: [i64; 2] = [1, 2]; return b; }
fn third(a: [i64; 3]) -> i64 { return a[0]; }
fn score() -> i64 { let a: [i64; 3] = two(); return third(a); }
"#;

/// `mindc check` says `message` at `place` with E2001, and the build writes no image.
fn refused(stem: &str, main: &str, place: &str, message: &str) {
    let (status, log) = check(stem, main, &[]);
    let line = format!("main.mind:{place}: error: {message} [type_check::E2001]");
    assert_eq!(status, 1, "{stem}: check must refuse\n{log}");
    assert!(log.contains(&line), "{stem}: {line:?} is absent\n{log}");
    assert_refused(stem, main, &[], &["E2001"]);
}

#[test]
fn a_name_of_a_pattern_is_a_new_name() {
    assert_both("bound", BOUND, &[], 5);
    let message =
        "an array element of type `i64` cannot hold this value of type `f64`: it is no integer";
    refused("bound_float", BOUND_FLOAT, "3:75", message);
}

#[test]
fn an_i64_name_stays_one_after_a_narrower_integer() {
    assert_both("widened", WIDENED, &[], 7);
    let message = "array element type mismatch for `S.a`: expected i64";
    refused("turned_float", TURNED_FLOAT, "2:61", message);
}

#[test]
fn a_field_of_floats_has_its_length() {
    assert_both("fields", FIELDS, &[], 6);
    let message = "array length mismatch for `S.a`: annotation [_; 3] but literal has 2 elements";
    refused("short_field", SHORT_FIELD, "2:36", message);
    let message = "array length mismatch for `S.a`: annotation [_; 1] but literal has 2 elements";
    refused("long_field", LONG_FIELD, "3:36", message);
}

#[test]
fn a_shorter_array_does_not_fill_a_place() {
    assert_both("same_lengths", SAME_LENGTHS, &[], 28);
    let message = "type mismatch: expected `[i64; 3]`, found `[i64; 2]`";
    for (stem, main, place) in [
        ("let", LET, "1:65"),
        ("argument", ARGUMENT, "2:60"),
        ("returned", RETURNED, "1:59"),
        ("stored", STORED, "2:85"),
        ("nested", NESTED, "1:71"),
    ] {
        refused(stem, main, place, message);
    }
    // Only index 0 is read, and it lies inside of the shorter array.
    let (status, log) = check("assigned", ASSIGNED, &[]);
    assert_eq!(status, 0, "{log}");
    assert!(!log.contains("value_change"), "{log}");
}

#[test]
fn a_name_of_a_shorter_array_is_judged_by_its_uses() {
    let message = "type mismatch: expected `[i64; 3]`, found `[i64; 2]`";
    refused("name_passed_on", NAME_PASSED_ON, "3:59", message);
    let (status, log) = check("index_inside", INDEX_INSIDE, &[]);
    assert_eq!(status, 0, "a warning refuses nothing\n{log}");
    assert!(log.contains("type_check::value_change"), "{log}");
    let (passes, log) = eval_passes("index_inside_test", INDEX_INSIDE, &[], 1);
    assert!(passes, "mindc test must give 1:\n{log}");
    let (status, log) = check("computed_index", COMPUTED_INDEX, &[]);
    assert_eq!(status, 0, "a warning refuses nothing\n{log}");
    assert!(log.contains("main.mind:2:39: warn: "), "{log}");
    assert!(log.contains("type_check::value_change"), "{log}");
}

/// A value that no name holds has the length of its declaration too, and an assignment in one
/// function says nothing of a name of another one.
#[test]
fn a_shorter_array_of_each_form_does_not_fill_a_place() {
    assert_both("same_by_each_form", SAME_BY_EACH_FORM, &[], 18);
    let (status, log) = check("same_parts", SAME_PARTS, &[]);
    assert_eq!(status, 0, "{log}");
    let message = "type mismatch: expected `[i64; 3]`, found `[i64; 2]`";
    for (stem, main, place) in [
        ("other_function", OTHER_FUNCTION, "2:65"),
        ("result_argument", RESULT_ARGUMENT, "3:34"),
        ("result_let", RESULT_LET, "3:39"),
        ("of_field", OF_FIELD, "4:59"),
        ("of_element", OF_ELEMENT, "3:67"),
        ("tuple_part", TUPLE_PART, "3:54"),
        ("of_return", OF_RETURN, "3:33"),
    ] {
        refused(stem, main, place, message);
    }
    // No index past the end is read for certain: a warning.
    let (status, log) = check("whole_tuple", WHOLE_TUPLE, &[]);
    assert_eq!(status, 0, "{log}");
    assert!(log.contains("type_check::value_change"), "{log}");
    let (status, log) = check("branch_value", BRANCH_VALUE, &[]);
    assert_eq!(status, 0, "{log}");
}

#[test]
fn mindc_test_refuses_a_float_in_an_integer_array() {
    assert_both("integers", INTEGERS, &[], 3);
    let message =
        "an array element of type `i64` cannot hold this value of type `f64`: it is no integer";
    refused("one_float", ONE_FLOAT, "1:46", message);
    let (passes, log) = eval_passes("one_float_test", ONE_FLOAT, &[], 3);
    assert!(
        !passes && log.contains(message),
        "mindc test must refuse:\n{log}"
    );
}

#[test]
fn a_variant_of_a_plain_enum_casts_to_its_number_in_mindc_test() {
    assert_both("two_modules", TWO_MODULES, &[], 220);
    assert_both("variants", VARIANTS, &[], 34);
}
