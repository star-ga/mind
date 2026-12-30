// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A whole number written in a float place is that float. Where the type does not hold the
//! number exactly, the check names both numbers; a truth value there is refused.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test whole_number_in_a_float_place`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{legs, name_rows};

const T: &str = "whole_number_in_a_float_place";

/// The places of an `f64`; `{N}` is the number.
const PLACES: &[(&str, &str)] = &[
    ("local", "fn main() -> i64 { let z: f64 = {N}; return 0; }"),
    (
        "argument",
        "fn f(x: f64) -> i64 { return 0; }\nfn main() -> i64 { return f({N}); }",
    ),
    (
        "field",
        "struct P { x: f64 }\nfn main() -> i64 { let p = P { x: {N} }; return 0; }",
    ),
    (
        "result",
        "fn f() -> f64 { return {N}; }\nfn main() -> i64 { let z = f(); return 0; }",
    ),
];

fn check(stem: &str, src: &str, number: &str) -> (i32, String) {
    legs::check(T, stem, &format!("{}\n", src.replace("{N}", number)))
}

#[test]
fn a_number_that_the_float_does_not_hold_has_a_warning() {
    for (stem, src) in PLACES {
        let (rc, out) = check(stem, src, "9007199254740993");
        assert_eq!(rc, 0, "{stem}: {out}");
        let words = "is 9007199254740993, which `f64` does not hold: its value is 9007199254740992";
        assert_eq!(out.matches(words).count(), 1, "{stem}: {out}");
        for number in ["9007199254740992", "-3", "16777217"] {
            let (rc, out) = check(&format!("{stem}_held"), src, number);
            assert!(rc == 0 && !out.contains("does not hold"), "{stem}: {out}");
        }
    }
    let src = "fn main() -> i64 { let z: f32 = {N}; return 0; }";
    let (_, out) = check("single", src, "16777217");
    let words = "is 16777217, which `f32` does not hold: its value is 16777216";
    assert!(out.contains(words), "{out}");
    let (_, out) = check("whole", src, "16777216");
    assert!(!out.contains("does not hold"), "{out}");
}

#[test]
fn a_truth_value_is_no_float() {
    for (stem, src) in PLACES {
        for word in ["true", "false"] {
            let (rc, out) = check(&format!("{stem}_{word}"), src, word);
            assert!(rc != 0 && out.contains("E20"), "{stem}: {word}: {out}");
        }
    }
}

/// A record with a number, and a function with it.
fn held(field: &str, result: &str, body: &str) -> String {
    format!("struct S {{ v: {field} }}\nfn f(s: S) -> {result} {{ {body} }}\n")
}

fn main_of(body: &str) -> String {
    format!("fn main() -> i64 {{ {body} }}\n")
}

/// 0.10.8 kept the integer itself in a name of a float type, so it had each of these programs right,
/// the number above 2^53 too. Release 0.11 refuses the value at its place.
///
/// Mutants: `float_words::is_part` that takes no part; `hold_word` that leaves the type; a cast of
/// the name at the `return` in the place of its type (`big`).
#[test]
fn an_integer_in_a_float_name_is_returned_as_it_is() {
    let call = |v: &str| main_of(&format!("return f(S {{ v: {v} }});"));
    let one = "let x: f64 = s.v; return x;";
    let rows = [
        ("field", held("i64", "i64", one) + &call("7"), 7, ""),
        (
            "main",
            "struct S { v: i64 }\n".to_string()
                + &main_of("let s = S { v: 7 }; let x: f64 = s.v; return x;"),
            7,
            "",
        ),
        (
            "big",
            held("i64", "i64", one)
                + &main_of("return f(S { v: 9007199254740993 }) - 9007199254740990;"),
            3,
            "",
        ),
        (
            "low",
            held("i64", "i64", one) + &main_of("return f(S { v: 0 - 7 }) + 10;"),
            3,
            "",
        ),
        ("small", held("i32", "i64", one) + &call("7"), 7, ""),
        ("truth", held("bool", "i64", one) + &call("true"), 1, ""),
        (
            "single",
            held("i64", "i64", "let x: f32 = s.v; return x;") + &call("7"),
            7,
            "",
        ),
        (
            "narrow_result",
            held("i64", "i32", one) + &main_of("return f(S { v: 7 }) as i64;"),
            7,
            "",
        ),
        (
            "truth_result",
            held("i64", "bool", one) + &main_of("if f(S { v: 2 }) { return 7; } return 3;"),
            7,
            "",
        ),
        (
            "list",
            main_of("let v: Vec<i64> = [7, 8]; let x: f64 = v[0]; return x;"),
            7,
            "",
        ),
        (
            "array",
            main_of("let v = [7, 8]; let x: f64 = v[0]; return x;"),
            7,
            "",
        ),
        (
            "index",
            held(
                "i64",
                "i64",
                "let x: f64 = s.v; let a = [5, 6, 7]; return a[x];",
            ) + &call("2"),
            7,
            "",
        ),
        (
            "shown",
            held("i64", "i64", "let x: f64 = s.v; print(x); return x;") + &call("7"),
            7,
            "7",
        ),
        (
            "two_ways",
            held(
                "i64",
                "i64",
                "let x: f64 = s.v; if s.v == 3 { return x; } return x;",
            ) + &call("7"),
            7,
            "",
        ),
        (
            "again",
            held(
                "i64",
                "i64",
                "let mut x: f64 = s.v; let mut i = 0; while i < 3 { x = s.v; i += 1; } return x;",
            ) + &call("7"),
            7,
            "",
        ),
    ];
    for (row, program, status, want) in rows {
        let row = format!("float_word_{row}");
        name_rows::ends(&row, &program, &[], status, want);
        let words = "this change is refused from 0.11 on";
        name_rows::warned(&row, &program, &[], "narrowing", words);
    }
}

/// A float is no integer, and a name that a calculation reads is the float of its type.
///
/// Mutants: `float_words` that takes a name with another reader, or a value that is no part.
#[test]
fn a_float_is_not_returned_as_an_integer() {
    let call = main_of("return f(S { v: 7 });");
    let float = main_of("return f(S { v: 7.0 });");
    let lost = "expected an integer, and this is a float";
    let one = "let x: f64 = s.v; return x;";
    let rows = [
        ("field", held("f64", "i64", one) + &float),
        (
            "half",
            held(
                "i64",
                "i64",
                "let x: f64 = s.v; let h = x * 0.5; print(h > 1.0); return x;",
            ) + &call,
        ),
        (
            "half_first",
            held(
                "i64",
                "i64",
                "let x: f64 = s.v; if x > 6.5 { return 1; } return x;",
            ) + &call,
        ),
        (
            "float_later",
            held("i64", "i64", "let mut x: f64 = s.v; x = 8.0; return x;") + &call,
        ),
        (
            "minus",
            held("i64", "i64", "let x: f64 = s.v; return -x;") + &call,
        ),
    ];
    for (row, program) in rows {
        name_rows::refused(
            &format!("float_word_no_{row}"),
            &program,
            &[],
            "E2001",
            lost,
        );
    }
    for number in ["7.5", "7.0", "7"] {
        let program = main_of(&format!("let x: f64 = {number}; return x;"));
        let row = format!("float_word_written_{}", number.replace('.', "_"));
        for (way, log) in name_rows::said(&row, &program, &[]) {
            let refused = way == "check" || log.contains("error[");
            assert!(refused, "{row}: {way}\n{log}");
        }
    }
}
