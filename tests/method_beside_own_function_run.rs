// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A method of a string or of a std collection means the function of std, also when the program
//! has a function with the name that the method has as a call: `s.len()` is the length of `s`
//! beside an own `fn string_len`. A call by that name stays the call of the program's function.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;

use common::project_parity::{assert_both, check};

/// A function of the program that must not run for the method, the statements of `score` behind
/// `let s: string = "abcde"`, its result, and the right value of it.
type Row = (&'static str, &'static str, &'static str, &'static str, i64);

const ROWS: &[Row] = &[
    (
        "len",
        "fn string_len(s: string) -> i64 {\n    return 77\n}\n",
        "",
        "s.len()",
        5,
    ),
    (
        "get_byte",
        "fn string_get_byte(s: string, i: i64) -> i64 {\n    return 77\n}\n",
        "",
        "s.get_byte(1)",
        98,
    ),
    (
        "starts_with",
        "fn string_starts_with(s: string, p: string) -> i64 {\n    return 77\n}\n",
        "",
        "s.starts_with(\"ab\")",
        1,
    ),
    (
        "contains",
        "fn string_contains(s: string, p: string) -> i64 {\n    return 77\n}\n",
        "",
        "s.contains(\"cd\")",
        1,
    ),
    (
        "eq",
        "fn string_eq(s: string, p: string) -> i64 {\n    return 77\n}\n",
        "",
        "s.eq(\"abcde\")",
        1,
    ),
    (
        "slice",
        "fn string_slice(s: string, a: i64, b: i64) -> string {\n    return \"zzzzzzzzz\"\n}\n",
        "    let t: string = s.slice(1, 3)\n",
        "t.len()",
        2,
    ),
    (
        "slice_from",
        "fn string_slice_from(s: string, a: i64) -> string {\n    return \"zzzzzzzzz\"\n}\n",
        "    let t: string = s.slice_from(2)\n",
        "t.len()",
        3,
    ),
    (
        "trim",
        "fn string_trim(s: string) -> string {\n    return \"zzzzzzzzz\"\n}\n",
        "    let p: string = \"  ab  \"\n    let t: string = p.trim()\n",
        "t.len()",
        2,
    ),
    (
        "push_byte",
        "fn string_push_byte(s: string, b: i64) -> string {\n    return \"zzzzzzzzz\"\n}\n",
        "    let t: string = s.push_byte(65)\n",
        "t.len()",
        6,
    ),
    (
        "push_str",
        "fn string_push_str(s: string, b: string) -> string {\n    return \"zzzzzzzzz\"\n}\n",
        "    let t: string = s.push_str(\"xy\")\n",
        "t.len()",
        7,
    ),
    (
        "push_i64",
        "fn string_push_i64(s: string, b: i64) -> string {\n    return \"zzzzzzzzz\"\n}\n",
        "    let t: string = s.push_i64(12)\n",
        "t.len()",
        7,
    ),
];

fn score(setup: &str, expr: &str) -> String {
    format!("fn score() -> i64 {{\n    let s: string = \"abcde\"\n{setup}    return {expr}\n}}\n")
}

#[test]
fn beside_a_function_of_the_file() {
    for (name, own, setup, expr, value) in ROWS {
        let main = format!("{own}{}", score(setup, expr));
        assert_both(&format!("own_{name}"), &main, &[], *value);
    }
}

#[test]
fn beside_a_pub_function_of_an_imported_module() {
    for (name, own, setup, expr, value) in ROWS {
        let main = format!("use kit\n{}", score(setup, expr));
        let lib = format!("pub {own}");
        assert_both(&format!("pub_{name}"), &main, &[("kit", &lib)], *value);
    }
}

#[test]
fn beside_a_private_function_of_another_file() {
    for (name, own, setup, expr, value) in ROWS {
        let touched = format!("    let z: i64 = other.touch()\n{setup}");
        let main = format!("use other\n{}", score(&touched, expr));
        let other = format!("{own}pub fn touch() -> i64 {{\n    return 0\n}}\n");
        assert_both(&format!("priv_{name}"), &main, &[("other", &other)], *value);
    }
}

/// Catches: a way without a value taken for a stored value that is no text, so that `mindc test`
/// finds no `.len()` for the result. Red when `no_value` always gives `Fact::NOTHING`.
#[test]
fn a_text_function_with_an_open_end_has_a_length_on_both_engines() {
    let forms = [
        (
            "guards",
            "if k == 1 { return \"abcde\" } if k == 2 { return \"xy\" }",
        ),
        ("value_without_else", "if k == 1 { \"abcde\" }"),
        (
            "empty_arm",
            "match k { 1 => { return \"abcde\" }, _ => { } }",
        ),
        (
            "branch_that_only_binds",
            "if k == 1 { return \"abcde\" } else { let z = 0 }",
        ),
    ];
    for (stem, body) in forms {
        let main = format!(
            "fn name(k: i64) -> String {{ {body} }}\n\
             fn score() -> i64 {{\n    return name(1).len()\n}}\n"
        );
        assert_both(&format!("open_text_{stem}"), &main, &[], 5);
    }
}

#[test]
fn a_method_written_in_an_imported_module() {
    let lib = "pub fn measure() -> i64 {\n    let s: string = \"abcde\"\n    return s.len()\n}\n";
    let main = "use kit\nfn string_len(s: string) -> i64 {\n    return 77\n}\n\
                fn score() -> i64 {\n    return kit.measure()\n}\n";
    assert_both("in_module", main, &[("kit", lib)], 5);
}

#[test]
fn an_array_has_its_own_length() {
    let main = "fn vec_len(v: i64) -> i64 {\n    return 77\n}\n\
                fn score() -> i64 {\n    let a: array<i64> = [3, 9]\n    return a.len()\n}\n";
    assert_both("array_len", main, &[], 2);
}

#[test]
fn a_call_by_the_name_is_the_function_of_the_program() {
    let own = "fn string_len(s: string) -> i64 {\n    return 7\n}\n";
    let main = format!("{own}{}", score("", "string_len(s) * 10 + s.len()"));
    assert_both("by_name", &main, &[], 75);
    // `check` names the function of the file that the method does not call.
    let (status, log) = check("by_name_warned", &main, &[]);
    assert_eq!(status, 0, "{log}");
    let named = "`string_len` of this file is not called";
    assert!(log.contains(named), "{log}");
    let main = format!("use kit\n{}", score("", "string_len(s) * 10 + s.len()"));
    let lib = format!("pub {own}");
    assert_both("by_name_imported", &main, &[("kit", &lib)], 75);
}

#[test]
fn a_method_that_std_does_not_have_is_the_function_of_the_program() {
    let own = "fn string_twice(s: string) -> i64 {\n    return s.len() * 2\n}\n";
    let main = format!("{own}{}", score("", "s.twice()"));
    assert_both("own_method", &main, &[], 10);
}
