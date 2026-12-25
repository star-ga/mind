// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A method of a value of std means the function of std in the checks and in the comparison of
//! texts too, beside a function of the program with the name that the method has as a call. A
//! type of the program with a name of std is one that the file can see.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;

use common::project_parity::{assert_both, assert_build, assert_refused, check, eval_passes};

/// The name of a row, the declarations of the program, the body of `score` and its right value.
type Whole = (&'static str, &'static str, &'static str, i64);

/// Two texts of a `Vec` with equal bytes: `score` is 1 when the texts were compared.
const HELD: &str = "    let s: string = \"abab\"\n    \
                    let v: Vec = vec_push(vec_push(vec_new(), s.slice(0, 2)), s.slice(2, 4))\n    \
                    if v.get(0) == v.get(1) {\n        return 1\n    }\n    return 2\n";

const ROWS: &[Whole] = &[
    (
        "texts_of_get_beside_a_text_function",
        "fn vec_get(v: Vec, i: i64) -> string {\n    return \"zz\"\n}\n",
        HELD,
        1,
    ),
    (
        "texts_of_get_beside_a_number_function",
        "fn vec_get(v: Vec, i: i64) -> i64 {\n    return 9\n}\n",
        HELD,
        1,
    ),
];

#[test]
fn a_method_of_std_is_checked_and_compared_as_the_function_of_std() {
    // `get` of std has no type for a text, so `==` of two of them is refused, whatever the own
    // function gives: the texts are never compared as numbers.
    for (name, own, body, value) in ROWS {
        let main = format!("use std.vec\n{own}fn score() -> i64 {{\n{body}}}\n");
        assert_refused(&format!("checked_{name}"), &main, &[], &["E2038"]);
        let (ok, log) = eval_passes(&format!("checked_{name}"), &main, &[], *value);
        assert!(!ok && log.contains("E2038"), "{name}: {log}");
    }
}

/// Rows that the build runs and `mindc test` stops by name: it has no method `.get()`.
const BUILT: &[Whole] = &[
    (
        "fewer_parameters",
        "fn vec_get(v: Vec) -> i64 {\n    return 9\n}\n",
        "    let v: Vec = vec_push(vec_new(), 5)\n    return v.get(0)\n",
        5,
    ),
    (
        "another_record",
        "struct P {\n    n: i64,\n}\nfn vec_get(p: P, i: i64) -> i64 {\n    return p.n\n}\n",
        "    let v: Vec = vec_push(vec_new(), 5)\n    return v.get(0)\n",
        5,
    ),
    (
        "float_parameter",
        "struct Q {\n    n: i64,\n}\nfn vec_get(v: Vec, i: f64) -> f64 {\n    return i\n}\n",
        "    let v: Vec = vec_push(vec_new(), 5)\n    return v.get(0)\n",
        5,
    ),
];

#[test]
fn a_method_of_std_beside_a_function_of_the_program_is_built() {
    for (name, own, body, value) in BUILT {
        let main = format!("use std.vec\n{own}fn score() -> i64 {{\n{body}}}\n");
        let stem = format!("built_{name}");
        assert_build(&stem, &main, &[], *value);
        let (ok, log) = eval_passes(&stem, &main, &[], *value);
        let named = log.contains("unsupported: unknown method .get()");
        assert!(!ok && named, "{stem}: mindc test stops by name\n{log}");
    }
}

/// The written calls of the same two programs stand in the tests above: `vec_push` is the
/// function of the program there, and `string_slice(s, a)` is its own too.
#[test]
fn a_method_beside_a_function_of_the_program_is_refused_where_it_is_not_typed() {
    let main = "use std.vec\nfn vec_push(v: Vec, x: i64) -> Vec {\n    return v\n}\n\
                fn score() -> i64 {\n    let s: string = \"abab\"\n    let e: Vec = vec_new()\n    \
                let f: Vec = e.push(s.slice(0, 2))\n    let v: Vec = f.push(s.slice(2, 4))\n    \
                if v.get(0) == v.get(1) {\n        return 1\n    }\n    return 2\n}\n";
    let message = "`==` compares two operands whose types are not known at compile time";
    let (status, log) = check("texts_of_push_check", main, &[]);
    assert_eq!(status, 1, "{log}");
    let named = log.contains("[type_check::E2038]") && log.contains(message);
    assert!(named, "{log}");
    assert_refused("texts_of_push", main, &[], &["[E2038]", message]);
    let main = "fn string_slice(s: string, a: i64) -> i64 {\n    return a\n}\n\
                fn score() -> i64 {\n    let s: string = \"abcde\"\n    \
                return s.slice(1, 3).len()\n}\n";
    let needles = ["[E6009]", "the type of the receiver is unknown"];
    assert_refused("another_count_of_a_string", main, &[], &needles);
}

#[test]
fn a_call_with_another_count_than_std_takes_is_refused() {
    let main = "fn string_slice(s: string, a: i64) -> i64 {\n    return a\n}\n\
                fn score() -> i64 {\n    let s: string = \"abcde\"\n    \
                return s.slice(1)\n}\n";
    // Only the own function takes one number, so the call means it, in the build and in
    // `mindc test`.
    assert_both("short_slice", main, &[], 1);
    let main = main.replace("s.slice(1)", "s.slice().len()");
    let needles = ["expects 2 argument(s); got 0"];
    assert_refused("no_slice", &main, &[], &needles);
}

#[test]
fn an_imported_record_with_the_fields_of_std_is_the_programs() {
    let lib = "pub struct Vec {\n    addr: i64,\n    len: i64,\n    cap: i64,\n}\n\
               pub fn vec_len(v: Vec) -> i64 {\n    return 77\n}\n";
    let main = "use leaf\nfn score() -> i64 {\n    \
                let v: Vec = Vec { addr: 0, len: 5, cap: 8 }\n    return v.len()\n}\n";
    assert_both("imported_record", main, &[("leaf", lib)], 77);
}

#[test]
fn a_type_of_a_file_that_is_not_imported_changes_nothing() {
    let odd = "pub enum Map {\n    A,\n    B,\n}\n";
    let other = "use odd\npub fn seven() -> i64 {\n    return 7\n}\n";
    let main = "use std.map\nuse other\nfn map_len(m: Map) -> i64 {\n    return 77\n}\n\
                fn score() -> i64 {\n    let m: Map = map_insert(map_new(), 1, 2)\n    \
                return m.len() + other.seven()\n}\n";
    let modules = [("odd", odd), ("other", other)];
    assert_both("unrelated_type", main, &modules, 8);
}

#[test]
fn an_argument_of_another_class_than_std_takes_is_refused() {
    let main = "use std.vec\nstruct Q {\n    n: i64,\n}\n\
                fn vec_get(v: Vec, i: f64) -> f64 {\n    return i\n}\n\
                fn score() -> i64 {\n    let v: Vec = vec_push(vec_new(), 5)\n    \
                return v.get(1.5)\n}\n";
    assert_refused("float_index", main, &[], &["RFC 0011"]);
}
