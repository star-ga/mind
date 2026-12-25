// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `==` and `!=` by parts in every place of a program, in two modules, and with each side run once.
//! The table of all pairs of forms is `compound_equality_run`.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test compound_equality_places_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    Modules, assert_both_true, assert_build, assert_native_equal_or_refused, eval_passes,
    printed_text,
};
use common::{mind_bin, require_mindc, scratch_dir};
use std::process::Command;

/// The name, the body and the value of a function.
type Row = (&'static str, &'static str, i64);

/// The rows as one program: `score()` is 1, else 10 and the place of the first wrong row.
fn rows(decls: &str, rows: &[Row]) -> String {
    let mut out = decls.to_string();
    let mut calls = String::new();
    for (at, (name, body, value)) in rows.iter().enumerate() {
        out += &format!("fn r_{name}() -> i64 {{ {body} }}\n");
        calls += &format!("if r_{name}() != ({value}) {{ return {}; }}\n", at + 10);
    }
    out + &format!("fn score() -> i64 {{\n{calls}return 1;\n}}\n")
}

fn assert_rows(stem: &str, decls: &str, modules: Modules, all: &[Row]) {
    assert_both_true(stem, &rows(decls, all), modules);
    let mut wrong = all.to_vec();
    wrong.last_mut().expect("a row").2 += 1;
    let last = i64::try_from(all.len() + 9).expect("few rows");
    let (stem, wrong) = (format!("{stem}_control"), rows(decls, &wrong));
    assert!(!eval_passes(&stem, &wrong, modules, 1).0, "{stem}");
    assert_build(&stem, &wrong, modules, last);
}

const PLACES: &str = "struct S { t: (i64, u8), o: Option<i64> }\n\
    fn opt(x: i64) -> Option<i64> { if x > 0 { return Some(x); } return None; }\n\
    fn pair(x: i64) -> (i64, i64) { return (x, 2); }\n\
    fn res(x: i64) -> Result<i64, String> { if x > 0 { return Ok(x); } return Err(\"no\"); }\n\
    fn eq(a: (i64, i64), b: (i64, i64)) -> bool { return a == b; }\n\
    fn as_num(b: bool) -> i64 { if b { return 1; } return 0; }\n";

#[test]
fn the_comparison_in_every_place_of_a_program() {
    let all: [Row; 39] = [
        ("literals", "return as_num((1, 2) == (1, 2));", 1),
        ("literals_ne", "return as_num((1, 2) != (1, 3));", 1),
        ("calls", "return as_num(pair(4) == pair(4));", 1),
        ("calls_differ", "return as_num(pair(4) == pair(5));", 0),
        ("none_right", "return as_num(opt(0) == None);", 1),
        ("none_left", "return as_num(None == opt(0));", 1),
        ("none_some", "return as_num(opt(0) == Some(0));", 0),
        ("some_none", "return as_num(Some(0) != opt(0));", 1),
        ("ok_err", "return as_num(res(1) == res(0));", 0),
        ("err_text", "return as_num(res(0) == res(0 - 1));", 1),
        ("err_literal", "return as_num(res(0) == Err(\"no\"));", 1),
        ("returned", "return as_num(eq((1, 2), (1, 2)));", 1),
        ("in_if", "if pair(1) == (1, 2) { return 7; } return 0;", 7),
        (
            "in_else",
            "if pair(1) != (1, 2) { return 7; } else { return 5; }",
            5,
        ),
        (
            "value_if",
            "let r = if opt(3) == Some(3) { 8 } else { 9 }; return r;",
            8,
        ),
        (
            "in_while",
            "let mut i: i64 = 0; while (i, 1) != (3, 1) { i = i + 1; } return i;",
            3,
        ),
        (
            "in_for",
            "let mut n: i64 = 0; for i in 0..4 { if (i, 2) != pair(2) { n = n + 1; } } return n;",
            3,
        ),
        (
            "and",
            "return as_num(pair(1) == (1, 2) && opt(1) == Some(1));",
            1,
        ),
        (
            "or",
            "return as_num(pair(1) == (2, 2) || opt(1) == Some(1));",
            1,
        ),
        ("not", "return as_num(!(pair(1) == (1, 2)));", 0),
        (
            "in_assert",
            "assert pair(1) == (1, 2), \"parts\"; return 4;",
            4,
        ),
        (
            "let_bool",
            "let b = pair(1) == (1, 2); if b { return 6; } return 0;",
            6,
        ),
        (
            "let_declared",
            "let b: bool = opt(1) != None; return as_num(b);",
            1,
        ),
        (
            "of_bools",
            "return as_num((pair(1) == (1, 2)) == (opt(1) == Some(1)));",
            1,
        ),
        (
            "arm",
            "return match opt(5) { Option::Some(x) => as_num((x, 1) == (5, 1)), Option::None => 9, };",
            1,
        ),
        (
            "payload",
            "let o: Option<(i64, i64)> = Some((1, 2)); \
             return match o { Option::Some(x) => as_num(x == (1, 2)), Option::None => 9, };",
            1,
        ),
        (
            "fields",
            "let a = S { t: (1, 2), o: Some(3) }; let b = S { t: (1, 2), o: None }; \
             return as_num(a.t == b.t) + 2 * as_num(a.o == b.o);",
            1,
        ),
        ("self", "let a = pair(3); return as_num(a == a);", 1),
        (
            "assigned",
            "let mut a = pair(3); a = pair(4); return as_num(a == pair(4));",
            1,
        ),
        (
            "unknown_first",
            "let mut a = None; a = Some(4); return as_num(a == opt(4));",
            1,
        ),
        (
            "largest_u64",
            "let a: (u64, i64) = (18446744073709551615, 1); \
             return as_num(a == (18446744073709551615, 1));",
            1,
        ),
        (
            "after_unsigned",
            "let a: (u64, i8) = (5, 1); let b: (u64, i8) = (5, 0 - 1); return as_num(a != b);",
            1,
        ),
        (
            "tuple_part",
            "let t = (opt(1), pair(2)); return as_num(t.0 == Some(1)) + as_num(t.1 == (2, 2));",
            2,
        ),
        // The parser gives `true` as the number 1: both engines know the word.
        (
            "bool_literal",
            "let t: (bool, i64) = (true, 1); \
             return as_num(t == (true, 1)) + 2 * as_num(t == (false, 1));",
            1,
        ),
        (
            "bool_payload",
            "let o: Option<bool> = Some(false); return as_num(o == Some(false));",
            1,
        ),
        ("bool_both", "return as_num((1 < 2, 1) == (true, 1));", 1),
        // A literal from 2 to the 63 on has the bits of a negative number.
        (
            "first_unsigned",
            "let a: (u64, i64) = (9223372036854775808, 1); \
             return as_num(a == (9223372036854775808, 1)) + 2 * as_num(a == (9223372036854775807, 1));",
            1,
        ),
        (
            "second_unsigned",
            "let a: (u64, i64) = (9223372036854775809, 1); \
             return as_num(a == (9223372036854775809, 1)) + 2 * as_num(a == (9223372036854775808, 1));",
            1,
        ),
        (
            "least_signed",
            "let a: (i64, i64) = (-9223372036854775808, 1); \
             return as_num(a == (-9223372036854775808, 1)) + 2 * as_num(a == (9223372036854775807, 1));",
            1,
        ),
    ];
    assert_rows("eq_places", PLACES, &[], &all);
}

/// The functions that compare name the variant with its enum, and a program may leave the enum out.
#[test]
fn a_variant_of_an_option_or_a_result_has_two_names() {
    let mut main = "fn as_num(b: bool) -> i64 { if b { return 1; } return 0; }\n\
        fn score() -> i64 {\n    let mut m: i64 = 0;\n"
        .to_string();
    let some = [
        ("Some(4)", 4),
        ("Option::Some(4)", 4),
        ("None", 9),
        ("Option::None", 9),
    ];
    let ok = [
        ("Ok(4)", 4),
        ("Result::Ok(4)", 4),
        ("Err(5)", 15),
        ("Result::Err(5)", 15),
    ];
    let arms = [
        ("Option<i64>", some, "Some(x) => x, _ => 9"),
        (
            "Option<i64>",
            some,
            "Option::Some(x) => x, Option::None => 9",
        ),
        ("Result<i64, i64>", ok, "Ok(x) => x, Err(e) => e + 10"),
        (
            "Result<i64, i64>",
            ok,
            "Result::Ok(x) => x, Result::Err(e) => e + 10",
        ),
    ];
    let mut at = 0;
    for (ty, values, arms) in arms {
        for (value, wanted) in values {
            main += &format!(
                "    let v{at}: {ty} = {value};\n    let g{at}: i64 = match v{at} {{ {arms}, }};\n\
                 \x20   m = m + as_num(g{at} == {wanted});\n"
            );
            at += 1;
        }
    }
    main += "    if m == 16 { return 1; }\n    return 0;\n}\n";
    assert_both_true("eq_variant_names", &main, &[]);
}

/// The parser takes 256 levels: the function that compares has one statement for each part.
#[test]
fn a_long_tuple_and_a_deep_one_compare() {
    for parts in [255, 256, 260] {
        let ones = "1, ".repeat(parts - 1);
        let main = format!(
            "fn score() -> i64 {{\n    let a = ({ones}1);\n    let b = ({ones}1);\n    \
             let c = ({ones}2);\n    if a != b {{ return 2; }}\n    if a == c {{ return 3; }}\n    \
             return 1;\n}}\n"
        );
        assert_both_true(&format!("eq_long_{parts}"), &main, &[]);
    }
    let mut main = "fn score() -> i64 {\n    let a0 = (1, 2);\n    let b0 = (1, 2);\n    \
        let c0 = (1, 3);\n"
        .to_string();
    for at in 0..100 {
        for name in ["a", "b", "c"] {
            main += &format!("    let {name}{} = ({name}{at}, 5);\n", at + 1);
        }
    }
    main +=
        "    if a100 != b100 { return 2; }\n    if a100 == c100 { return 3; }\n    return 1;\n}\n";
    assert_both_true("eq_deep", &main, &[]);
}

/// Two modules write their own functions, also for one type, and a project links them.
#[test]
fn the_comparison_in_two_modules_of_a_project() {
    let lib = "pub enum Hue { Red, Blue }\n\
        pub fn hue(x: i64) -> Option<Hue> { if x > 0 { return Some(Hue::Blue); } return None; }\n\
        pub fn both(x: i64) -> (i64, String) { return (x, \"t\"); }\n\
        pub fn inside() -> i64 {\n    if both(1) == both(1) { return 1; }\n    return 0;\n}\n";
    let main = "use lib_a;\n\
        fn score() -> i64 {\n    if lib_a.both(2) != lib_a.both(2) { return 3; }\n\
        \x20   if lib_a.hue(1) != lib_a.hue(2) { return 4; }\n\
        \x20   if lib_a.hue(1) == lib_a.hue(0) { return 5; }\n    return lib_a.inside();\n}\n";
    assert_both_true("eq_modules", main, &[("lib_a", lib)]);
}

#[test]
fn each_side_runs_once_and_the_left_one_first() {
    let main = "fn side(n: i64) -> (i64, i64) {\n    print(n);\n    return (n, 1);\n}\n\
        fn score() -> i64 {\n    if side(1) == side(2) { return 0; }\n    return 1;\n}\n";
    if let Some(text) = printed_text("eq_once", main) {
        assert_eq!(text.split_whitespace().collect::<Vec<_>>(), ["1", "2"]);
    }
}

#[test]
fn the_native_back_end_gives_the_same_value_or_refuses() {
    for (stem, body) in [
        ("tuple", "if (1, 2) == (1, 2) { return 1; } return 0;"),
        ("option", "if Some(1) == Some(1) { return 1; } return 0;"),
        (
            "result",
            "let a: Result<i64, i64> = Ok(1); if a == a { return 1; } return 0;",
        ),
    ] {
        let main = format!("fn score() -> i64 {{ {body} }}");
        assert_native_equal_or_refused(&format!("eq_native_{stem}"), &main, &[]);
    }
}

/// Whether `program` with `args` ends with success, and what it writes.
fn output(program: std::path::PathBuf, args: &[&str]) -> (bool, String) {
    let ran = Command::new(program).args(args).output().expect("spawn");
    let text = [ran.stdout, ran.stderr].concat();
    let text = String::from_utf8_lossy(&text).into_owned();
    (ran.status.success(), text)
}

const SAME: &str = "fn same(a: (i64, i64), b: (i64, i64)) -> bool { return a == b; }\n";

/// `mindc test` of a file with a comparison by parts and one test, which declares and returns
/// `returns`. The value of a test is the one of its call, and not the one of a function that the
/// compiler writes for the comparison.
fn assert_verdicts(rows: &[(&str, &str)], passes: bool) {
    let dir = scratch_dir("compound_equality_verdict");
    for (at, (returns, says)) in rows.iter().enumerate() {
        let path = dir.join(format!("{passes}_{at}.mind"));
        let source = format!("{SAME}#[test]\nfn verdict() -> {returns}\n");
        std::fs::write(&path, source).expect("source");
        let path = path.display().to_string();
        let (ok, log) = output(require_mindc(), &["test", &path]);
        assert_eq!(ok, passes, "{returns}\n{log}");
        assert!(log.contains(says), "{returns}: {says}\n{log}");
    }
}

/// The red control of `mindc test`: it stays, a failing test may never look green.
#[test]
fn a_failing_test_stays_red_beside_a_comparison_by_parts() {
    let rows = [
        ("Result<i64, i64> { return Err(3); }", "returned Err(3)"),
        (
            "Result<i64, String> { return Err(\"bad\"); }",
            "returned Err(bad)",
        ),
        ("bool { return false; }", "returned false"),
        ("bool { return same((1, 2), (1, 3)); }", "returned false"),
    ];
    assert_verdicts(&rows, false);
}

#[test]
fn a_passing_test_stays_green_beside_a_comparison_by_parts() {
    let rows = [
        ("Result<i64, i64> { return Ok(3); }", "verdict"),
        ("bool { return true; }", "verdict"),
        ("bool { return same((1, 2), (1, 2)); }", "verdict"),
    ];
    assert_verdicts(&rows, true);
}

/// `mind eval` prints the value of the last item on its first line.
#[test]
fn a_source_keeps_the_value_of_its_last_expression() {
    for (last, value) in [
        ("2 + 3 * 4", "14"),
        ("same((1, 2), (1, 2))", "1"),
        ("same((1, 2), (1, 3))", "0"),
    ] {
        let (_, log) = output(mind_bin(), &["eval", &format!("{SAME}{last}")]);
        assert_eq!(log.lines().next(), Some(value), "{last}\n{log}");
    }
}
