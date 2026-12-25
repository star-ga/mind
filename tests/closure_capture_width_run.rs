// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A closure reads a captured name with the type that the name has where the closure stands.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test closure_capture_width_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, assert_refused, check};

/// `mindc test` runs no closure, so the build alone gives the value.
fn run(stem: &str, top: &str, body: &str, expected: i64) {
    let src = format!("{top}fn score() -> i64 {{ {body} }}");
    assert_build(&format!("capture_{stem}"), &src, &[], expected);
}

const SUM: &str = "let f = |k; x: u8| -> u8 { x + k }\nreturn f(100) as i64";

/// Mutant: a captured name is an `i64`, the type of its slot.
#[test]
fn a_capture_of_each_width_keeps_its_type() {
    let sums = [
        ("u8", "200", 44),
        ("i8", "-56", 44),
        ("u16", "150", 250),
        ("i32", "150", 250),
        ("u32", "150", 250),
    ];
    for (ty, first, expected) in sums {
        let body = format!(
            "let k: {ty} = {first}
    let f = |k; x: {ty}| -> {ty} {{ x + k }}
    return f(100) as i64"
        );
        run(ty, "", &body, expected);
    }
    let alone = "let k: i32 = 6\nlet f = |k; x: i32| -> i32 { k }\nreturn f(3) as i64";
    run("alone", "", alone, 6);
    let inside = "let k: u8 = 5
    let f = |k; x: u8| -> u8 { let t: u8 = k
        t + 4 }
    return f(3) as i64";
    run("inside", "", inside, 9);
}

/// Mutant: only a written type of a `let` is read.
#[test]
fn a_capture_without_a_written_type_has_the_type_of_its_value() {
    run("cast", "", &format!("let k = 200 as u8\n{SUM}"), 44);
    let small = "fn small() -> u8 { return 200 }\n";
    run("call", small, &format!("let k = small()\n{SUM}"), 44);
    let record = "struct S { a: u8 }\n";
    let field = format!("let s = S {{ a: 200 }}\nlet k = s.a\n{SUM}");
    run("field", record, &field, 44);
    let constant = "let f = |K; x: u8| -> u8 { x + K }\nreturn f(100) as i64";
    run("constant", "const K: u8 = 200;\n", constant, 44);
    let twice = format!("let k: i64 = 9\nlet k: u8 = 200\n{SUM}");
    run("second_let", "", &twice, 44);
}

/// The same as without a closure: a name whose type nobody wrote has a warning, and a wider
/// written type is refused.
///
/// Mutant: a captured name has no type.
#[test]
fn a_wider_capture_is_no_part_of_a_narrower_result() {
    let open = format!("fn score() -> i64 {{ let k = 5\n{SUM} }}");
    let (status, text) = check("capture_open", &open, &[]);
    assert_eq!(status, 0, "{text}");
    assert!(text.contains("narrowing"), "{text}");
    let written = format!("fn score() -> i64 {{ let k: i64 = 5\n{SUM} }}");
    assert_refused("capture_wide", &written, &[], &["E2001"]);
}

/// A calculation with a captured integer wraps at the width of its type, as outside of the closure.
///
/// Mutant: the record of a closure holds each captured name in 64 bits.
#[test]
fn a_calculation_with_a_capture_wraps_as_outside_of_the_closure() {
    let half = "let f = |a; x: i64| -> i64 { let r: TY = (a + 20) / 2\n(r as i64) + x }\nif f(0) == WANT { return 1 }\nreturn 0";
    let whole =
        "let f = |a; x: i64| -> i64 { (a + 20) as i64 }\nif f(0) == WANT { return 1 }\nreturn 0";
    let less = "let f = |a; x: i64| -> i64 { if a + 20 < 100 { 1 } else { 0 } }\nif f(0) == WANT { return 1 }\nreturn 0";
    let rows = [
        ("u8", "250", 7, 14, 1),
        ("i8", "120", -58, -116, 1),
        ("u16", "65530", 7, 14, 1),
        ("i16", "32760", -16378, -32756, 1),
        ("u32", "4294967290", 7, 14, 1),
        ("i32", "2147483640", -1073741818, -2147483636, 1),
        ("i64", "100", 60, 120, 0),
    ];
    for (ty, first, halved, sum, small) in rows {
        for (form, body, expected) in [
            ("half", half, halved),
            ("whole", whole, sum),
            ("less", less, small),
        ] {
            let body = body
                .replace("TY", ty)
                .replace("WANT", &expected.to_string());
            let written = format!("let a: {ty} = {first}\n{body}");
            run(&format!("wrap_{form}_{ty}"), "", &written, 1);
        }
    }
    let first = half.replace("TY", "u8").replace("WANT", "7");
    let origins = [
        ("cast", "", "let a = 250 as u8"),
        (
            "call",
            "fn small() -> u8 { return 250 }\n",
            "let a = small()",
        ),
        ("copy", "", "let b: u8 = 250\nlet a = b"),
        ("sum", "", "let b: u8 = 240\nlet a = b + 10"),
        ("alias", "type Small = u8;\n", "let a: Small = 250"),
        (
            "field",
            "struct S { a: u8 }\n",
            "let s = S { a: 250 }\nlet a = s.a",
        ),
        ("element", "", "let l: array<u8> = [250, 1]\nlet a = l[0]"),
        ("second", "", "let a: i64 = 1\nlet a: u8 = 250"),
        (
            "branch",
            "",
            "let b: u8 = 250\nlet a = if b > 3 { b } else { 0 }",
        ),
        (
            "arm",
            "",
            "let b: u8 = 250\nlet a = match b { 3 => 0, _ => b }",
        ),
    ];
    for (stem, top, bound) in origins {
        run(
            &format!("wrap_of_{stem}"),
            top,
            &format!("{bound}\n{first}"),
            1,
        );
    }
    let constant = first.replace("|a;", "|K;").replace("(a +", "(K +");
    run("wrap_of_constant", "const K: u8 = 250;\n", &constant, 1);
    let wide = "fn score() -> i64 { let b: u8 = 1\nlet a: i64 = 300\nlet a = b as i64 + 300\n\
        let f = |a; x: i64| -> i64 { a + x }\nif f(1) == 302 { return 1 }\nreturn 0 }";
    assert_build("capture_wrap_of_wide", wide, &[], 1);
}

/// A sum of small integers that goes into an `i64` has the word that it has outside of a closure.
///
/// Mutant: each captured name is taken for one of 64 bits.
#[test]
fn a_small_calculation_on_its_way_into_an_i64_is_told() {
    let src = "fn area(w: i32) -> i64 { let f = |w; h: i64| -> i64 { w * w + h }\nreturn f(0) }\n\
        fn score() -> i64 { return area(100000) }";
    let (status, text) = check("capture_told", src, &[]);
    assert_eq!(status, 0, "{text}");
    assert!(text.contains("value_change"), "{text}");
}
