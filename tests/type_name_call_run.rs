// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function that is called on the name of its type, as in `Vec.len(v)`, gives a value of its
//! declared result: `print` writes it and `==` compares it.
//!
//! Mutants that turn this test red: `Decls::outer_fact` gives `Fact::Any` for the name of a type;
//! `Decls::method_fact` takes the name of the type for the first argument.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test type_name_call_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused, printed_text};

const RECORD: &str = "struct S { a: i64 }
fn s_name(n: i64) -> string { return \"abc\" }
fn s_pick<T>(n: i64, x: T) -> T { return x }
";

#[test]
fn print_writes_the_result_of_a_function_on_a_type() {
    let vec = "use std.vec;
fn score() -> i64 {
    let v: Vec<i64> = vec_push(vec_push(vec_new(), 4), 5)
    print(Vec.len(v))
    let n = Vec.len(v)
    print(n)
    print(Vec.get(v, 1))
    return 1
}";
    if let Some(text) = printed_text("type_call_print_vec", vec) {
        assert_eq!(text, "2\n2\n5\n");
    }
    let name = format!("{RECORD}fn score() -> i64 {{ print(S.name(1))\nreturn 1 }}");
    if let Some(text) = printed_text("type_call_print_text", &name) {
        assert_eq!(text, "abc");
    }
}

#[test]
fn a_comparison_reads_the_result_of_a_function_on_a_type() {
    let name = format!(
        "{RECORD}fn score() -> i64 {{ let s = S.name(1)
    if s == \"abc\" {{ return 7 }}
    return 8 }}"
    );
    assert_build("type_call_text", &name, &[], 7);
    let len = "use std.string;
fn score() -> i64 { let s: string = \"abcd\"
    if String.len(\"ab\") == String.len(\"cd\") { return String.len(s) }
    return 9 }";
    assert_both("type_call_len", len, &[], 4);
}

/// The build makes no instance of a generic function for such a call: it is refused with its
/// place, and `s_pick(1, 7)` is the way.
#[test]
fn a_generic_function_on_a_type_is_refused_by_name() {
    let place = "call of a generic function at these types of its arguments";
    for (stem, call) in [
        ("printed", "print(S.pick(1, 7))"),
        ("named", "let b = S.pick(1, 7)\nif b == 7 { return 2 }"),
        ("text", "print(S.pick(1, \"abc\"))"),
    ] {
        let main = format!("{RECORD}fn score() -> i64 {{ {call}\nreturn 1 }}");
        let needles = match stem {
            "named" => vec!["E6009", place],
            _ => vec!["error"],
        };
        assert_refused(&format!("type_call_generic_{stem}"), &main, &[], &needles);
    }
    let by_name = format!("{RECORD}fn score() -> i64 {{ return s_pick(1, 7) }}");
    assert_both("type_call_generic_by_name", &by_name, &[], 7);
}

/// A generic function of the file with the name of a method does not take the record of an import.
#[test]
fn a_method_of_an_imported_record_stays_beside_a_generic_function() {
    let store = "pub struct P { a: i64 }
pub fn p_new(n: i64) -> P { return P { a: n } }
pub fn p_id(p: P, x: i64) -> i64 { return p.a + x }
";
    let main = "import store;
fn p_id<T>(x: i64, y: T) -> i64 { return 50 }
fn score() -> i64 { let p: store.P = store.p_new(10)
    return p.id(3) }";
    assert_build("type_call_import_method", main, &[("store", store)], 13);
}

/// The result has the width and the sign that the function declares.
#[test]
fn the_result_of_a_function_on_a_type_has_its_width() {
    let small = "struct S { a: i64 }
fn s_small(n: i64) -> u8 { return n as u8 }
fn s_large(n: i64) -> u64 { return n as u64 }
fn score() -> i64 {
    let b = S.small(200)
    if S.large(-1) < 5 { return 1 }
    return ((b + 100) as i64) + ((S.small(200) + 100) as i64)
}";
    assert_build("type_call_width", small, &[], 88);
    let printed = small.replace(
        "let b = S.small(200)",
        "let b = S.small(200)\nprint(S.large(-1))",
    );
    if let Some(text) = printed_text("type_call_print_large", &printed) {
        assert_eq!(text, "18446744073709551615\n");
    }
}

/// What a `Vec` gives back may be a text that a push stored: `print` would write its address.
#[test]
fn an_element_that_may_be_a_text_is_refused() {
    let main = "use std.vec;
fn score() -> i64 { let v = Vec.push(vec_new(), \"abc\")
    print(Vec.get(v, 0))
    return 1 }";
    assert_refused("type_call_element", main, &[], &["lower.print_operand"]);
}
