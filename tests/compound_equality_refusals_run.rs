// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What `==` and `!=` by parts refuse, once, at the operator, in every command: a part that has no
//! `==` (E2005), two types that differ (E2004), and a payload of no type (E2003).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test compound_equality_refusals_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both_true, assert_wrong_program, eval_passes};
use common::{require_mindc, scratch_dir};
use std::process::Command;

const DECLS: &str = "struct P { x: i64 }\nenum V { A(i64), B }\nenum H { U, W }\nenum I { X, Y }\n\
    fn opt(x: i64) -> Option<i64> { return Some(x); }\n";
/// The text of a part that has no `==`, and of an operand without a known type.
const NONE: &str = "does not take a value of";
const OPEN: &str = "is not known";
const TYPES: &str = "compares values of two types";
const LATER: &str = "is not built yet";

/// The place and the text of each error of `mindc check`.
fn errors(stem: &str, source: &str) -> Vec<String> {
    let dir = scratch_dir("compound_equality").join(stem);
    std::fs::create_dir_all(&dir).expect("folder");
    std::fs::write(dir.join("main.mind"), source).expect("source");
    let out = Command::new(require_mindc())
        .args(["check", "main.mind"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc check");
    let text = [out.stdout, out.stderr].concat();
    let text = String::from_utf8_lossy(&text).into_owned();
    let rows = text
        .lines()
        .filter_map(|line| line.strip_prefix("main.mind:"));
    let rows = rows.filter(|row| !row.contains("fmt::drift"));
    rows.map(str::to_string).collect()
}

/// `value` is refused once, with `code` and `text`, at its first `==` or `!=`.
fn refused(stem: &str, lets: &str, value: &str, code: &str, text: &str) {
    let line = format!("    let r = {value};");
    let at = line.find("==").or_else(|| line.find("!=")).expect("an ==") + 1;
    // No line for no `let`, and no space at a line end: a lint warning would be a second entry.
    let lets = match lets.trim_end() {
        "" => String::new(),
        lets => format!("    {lets}\n"),
    };
    let main = format!("{DECLS}fn score() -> i64 {{\n{lets}{line}\n    return 0;\n}}\n");
    let row = main.lines().position(|l| l == line).expect("the line") + 1;
    let found = errors(stem, &main);
    assert_eq!(found.len(), 1, "{stem}: {found:?}");
    assert!(
        found[0].starts_with(&format!("{row}:{at}:")),
        "{stem}: {found:?}"
    );
    assert!(found[0].contains(code), "{stem}: {found:?}");
    assert!(found[0].contains(text), "{stem}: {found:?}");
    assert_wrong_program(&format!("eq_no_{stem}"), &main, &[], code);
}

#[test]
fn a_part_without_an_equality_is_named() {
    for (stem, lets, value, text) in [
        (
            "struct_first",
            "let p = P { x: 1 };",
            "(p, 1) == (p, 1)",
            "the type `P`",
        ),
        (
            "struct_last",
            "let p = P { x: 1 };",
            "(1, p) != (1, p)",
            "the type `P`",
        ),
        (
            "struct_option",
            "let a = Some(P { x: 1 });",
            "a == a",
            "the type `P`",
        ),
        (
            "struct_error",
            "let a: Result<i64, P> = Ok(1);",
            "a == a",
            "the type `P`",
        ),
        (
            "enum_payload",
            "let a = Some(V::A(1));",
            "a == a",
            "the type `V`",
        ),
        (
            "enum_unit_variant",
            "",
            "(V::B, 1) == (V::B, 1)",
            "the type `V`",
        ),
        (
            "beside_a_struct",
            "let p = P { x: 1 };",
            "p == (1, 2)",
            "the type `P`",
        ),
        (
            "deep",
            "let p = P { x: 1 };",
            "(1, (p, 2)) == (1, (p, 2))",
            "the type `P`",
        ),
        (
            "map",
            "let a: (map<i64, i64>, i64) = ({ 1: 2 }, 1);",
            "a == a",
            "a map",
        ),
        (
            "unit",
            "let a: Result<(), i64> = Err(1);",
            "a == a",
            "a `Result` that holds unit",
        ),
    ] {
        refused(stem, lets, value, "E2005", text);
        refused(&format!("{stem}_text"), lets, value, "E2005", NONE);
    }
}

#[test]
fn two_types_that_differ_are_refused() {
    for (stem, lets, value, text) in [
        (
            "length",
            "",
            "(1, 2) == (1, 2, 3)",
            "a tuple of 2 and a tuple of 3",
        ),
        (
            "families",
            "let a: Result<i64, i64> = Ok(1);",
            "opt(1) == a",
            "an `Option`",
        ),
        ("tuple_option", "", "opt(1) == (0, 1)", "a tuple of 2"),
        ("number", "", "opt(1) == 1", "an integer literal"),
        ("text", "", "opt(1) != \"1\"", "a string"),
        (
            "width",
            "let a: Option<i8> = Some(1); let b: Option<i64> = Some(1);",
            "a == b",
            "`i8` and `i64`",
        ),
        (
            "sign",
            "let a: (i8, i64) = (0 - 1, 1); let b: (u8, i64) = (255, 1);",
            "a == b",
            "`i8` and `u8`",
        ),
        (
            "literal_too_large",
            "let a: (i8, i64) = (1, 1);",
            "a == (257, 1)",
            "`i8` and an integer literal",
        ),
        ("float_place", "", "(1, 2) == (1, 2.5)", "a float literal"),
        ("bool_place", "", "(1, 2) == (1, true)", "`bool`"),
        ("string_place", "", "(1, \"a\") == (1, 2)", "a string"),
        ("enum_place", "", "(H::U, 1) == (I::X, 1)", "the type `H`"),
    ] {
        refused(stem, lets, value, "E2004", TYPES);
        refused(&format!("{stem}_text"), lets, value, "E2004", text);
    }
}

#[test]
fn a_payload_of_no_type_is_refused() {
    let text = "gives the type of a payload";
    refused("none_none", "", "None == None", "E2003", text);
    refused(
        "ok_ok",
        "let a = Ok(4); let b = Ok(4);",
        "a == b",
        "E2003",
        text,
    );
}

#[test]
fn a_type_that_is_not_known_is_refused() {
    // The pass reads 64 levels of one expression.
    let deep = format!("{}1{}", "(".repeat(100), ", 2)".repeat(100));
    refused(
        "deep_literal",
        "",
        &format!("{deep} == {deep}"),
        "E2005",
        OPEN,
    );
    // An assignment that changes what the first value said.
    for (stem, lets, value) in [
        ("family", "let mut a = Some(1); a = Ok(2);", "a == Some(2)"),
        (
            "number",
            "let b: i32 = 3; let mut a = (1, 2); a = (b, 2);",
            "a == (3, 2)",
        ),
    ] {
        refused(&format!("assigned_{stem}"), lets, value, "E2005", OPEN);
    }
    // 0.10.6 compared two addresses here and called equal values different. Beside a number the part
    // is one: see `a_part_that_nothing_types_is_the_number_beside_it`.
    let deflt = "fn deflt<T>(n: i64) -> T { return n; }\n";
    for (stem, body) in [
        ("part", "return Some(deflt(5)) == Some(deflt(5));"),
        ("tuple_part", "return (deflt(5), 1) == (deflt(5), 1);"),
        ("names", "let a = Some(deflt(5)); let b = a; return a == b;"),
        ("whole", "let a = deflt(0); return a == Some(5);"),
        (
            "stored",
            "let a: Option<i64> = Some(deflt(5)); return a == Some(5);",
        ),
    ] {
        let main = format!(
            "{deflt}fn same() -> bool {{ {body} }}\n\
             fn score() -> i64 {{ if same() {{ return 1; }} return 0; }}\n"
        );
        let found = errors(&format!("unknown_{stem}"), &main);
        assert!(found.iter().any(|e| e.contains(OPEN)), "{stem}: {found:?}");
        assert_wrong_program(&format!("eq_no_unknown_{stem}"), &main, &[], "E2005");
    }
    let main = "fn same<T>(a: Option<T>, b: Option<T>) -> bool { return a == b; }\n\
        fn score() -> i64 { if same(Some(1), Some(1)) { return 1; } return 0; }\n";
    let found = errors("generic", main);
    assert!(found.iter().any(|e| e.contains("E2005")), "{found:?}");
    assert!(found.iter().any(|e| e.contains(OPEN)), "{found:?}");
    assert_wrong_program("eq_no_generic", main, &[], "E2005");
}

/// The language has no operator that reads through a reference.
#[test]
fn a_reference_is_refused() {
    let line = "let a = (1, 2); let o = opt(1);";
    for (stem, lets, value) in [
        ("both", "", "&a == &a"),
        ("one", "", "&a == a"),
        ("option", "", "&o != &o"),
        // Not `r`: `let r = ..` of the program would hide it, and a lint warning is a second entry.
        ("local", "let q = &a;", "q == q"),
    ] {
        let lets = format!("{line} {lets}");
        refused(&format!("reference_{stem}"), &lets, value, "E2005", NONE);
    }
    for ty in ["(i64, i64)", "Option<i64>"] {
        let main = format!(
            "{DECLS}fn same(a: &{ty}, b: &{ty}) -> bool {{ return a == b; }}\n\
             fn score() -> i64 {{ return 1; }}\n"
        );
        let stem = format!("eq_no_reference_{}", ty.len());
        assert_wrong_program(&stem, &main, &[], "E2005");
    }
}

/// The numbers of `std.bignum` and `std.rational` are structs: two equal ones can have different
/// words, so they have no `==` here, at any depth.
#[test]
fn a_big_number_is_refused_at_any_depth() {
    for (at, (module, ty)) in [
        ("bignum", "BigInt"),
        ("rational", "Rat"),
        ("bignum", "(BigInt, i64)"),
        ("rational", "Option<Rat>"),
        ("bignum", "Result<i64, BigInt>"),
        ("bignum", "[BigInt; 2]"),
    ]
    .into_iter()
    .enumerate()
    {
        for symbol in ["==", "!="] {
            let main = format!(
                "use std.{module};\nfn same(a: {ty}, b: {ty}) -> bool {{ return a {symbol} b; }}\n\
                 fn score() -> i64 {{ return 1; }}\n"
            );
            let stem = format!("eq_no_big_{at}_{}", symbol == "==");
            assert_wrong_program(&stem, &main, &[], "E2005");
        }
    }
}

/// The body of a generic function is one for all calls: it compares one type, or it is refused.
#[test]
fn a_type_parameter_of_two_types_is_refused() {
    let same = "fn same<T>(a: T, b: T) -> i64 { if a == b { return 1; } return 0; }\n";
    for (stem, calls) in [
        ("numbers", "same((1, 2), (1, 3)) + same(5, 5)"),
        ("numbers_first", "same(5, 5) + same((1, 2), (1, 3))"),
        ("strings", "same(\"a\", \"a\") + same(Some(1), Some(1))"),
        (
            "lengths",
            "same((1, 2), (1, 2)) + same((1, 2, 3), (1, 2, 3))",
        ),
        ("parts", "same((1, 2), (1, 2)) + same((1, true), (1, true))"),
        ("families", "same(Some(1), Some(1)) + same((1, 1), (1, 1))"),
        ("enum_strings", "same(H::U, H::U) + same(\"a\", \"a\")"),
    ] {
        let main = format!("{DECLS}{same}fn score() -> i64 {{ return {calls}; }}\n");
        assert_wrong_program(&format!("eq_no_two_types_{stem}"), &main, &[], "E2005");
    }
    // The build has no function with two arguments of one type parameter: `mindc test` runs it.
    let main = format!(
        "{same}fn score() -> i64 {{ return same((1, 2), (1, 2)) + same((1, 2), (1, 3)); }}\n"
    );
    assert!(eval_passes("eq_one_type", &main, &[], 1).0);
    assert!(!eval_passes("eq_one_type_control", &main, &[], 2).0);
}

/// What the language has and no backend builds yet. Each value has a form that builds beside it.
/// The way for two arrays is a loop: a cast to `i64` would compare two addresses.
#[test]
fn an_array_is_compared_in_a_loop() {
    let way = "compare the elements in a loop";
    for (stem, lets, value) in [
        (
            "way_fixed",
            "let a: [i64; 2] = [1, 2]; let b: [i64; 2] = [1, 2];",
            "a == b",
        ),
        (
            "way_grown",
            "let a: array<i64> = [1]; let b: array<i64> = [1];",
            "a != b",
        ),
    ] {
        refused(stem, lets, value, "E2005", way);
    }
}

#[test]
fn a_part_that_is_not_built_yet_says_so() {
    for (stem, lets, value) in [
        ("float_tuple", "", "(1.5, 1) == (1.5, 1)"),
        ("float_option", "let a: Option<f64> = None;", "a == a"),
        ("array_option", "let a: Option<[i64; 2]> = None;", "a == a"),
        (
            "dynamic_option",
            "let a: Option<array<i64>> = None;",
            "a == a",
        ),
        ("array_constants", "", "[1, 2] == [1, 2]"),
        ("array_values", "let x = 1; let a = [x, 2];", "a != a"),
        ("array_beside_tuple", "let a = [1, 2];", "a == (1, 2)"),
        (
            "array_dynamic",
            "let a: array<i64> = [1]; let b: array<i64> = [1];",
            "a == b",
        ),
        // The value has another length than the first one: no fact of it is used.
        (
            "array_assigned",
            "let x: i64 = 1; let mut a: [i64; 2] = [1, 2]; a = [x, 3];",
            "a == [1, 3]",
        ),
    ] {
        refused(stem, lets, value, "E2005", LATER);
    }
    for (stem, value) in [("array", "A == A"), ("tuple", "(1, 2) == (1, 2)")] {
        let main = format!(
            "const A: [i64; 2] = [1, 2];\nconst B: bool = {value};\n\
             fn score() -> i64 {{ return 1; }}\n"
        );
        let found = errors(&format!("constant_{stem}"), &main);
        assert!(found.iter().any(|e| e.contains(LATER)), "{found:?}");
    }
}

/// Another operator keeps its refusal, and the comparison beside it is right.
#[test]
fn every_other_operator_stays_refused() {
    let lets = "let a = (1, 2); let o = opt(1);";
    for (at, value) in ["a < a", "a + a", "o >= o", "o & o", "o * o"]
        .iter()
        .enumerate()
    {
        let main = format!("{DECLS}fn score() -> i64 {{ {lets} let r = {value}; return 0; }}\n");
        assert_wrong_program(&format!("eq_no_operator_{at}"), &main, &[], "E2005");
    }
    let main = format!(
        "{DECLS}fn score() -> i64 {{ {lets} if a == a && o == opt(1) {{ return 1; }} return 0; }}\n"
    );
    assert_both_true("eq_operator_control", &main, &[]);
}
