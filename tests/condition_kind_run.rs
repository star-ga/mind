// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value that is no number is no condition. An `Option`, a `Result`, an enum with a value in a
//! variant and a tuple run as the address of a record, so `if o` was taken for `None` too: E2001,
//! also in a module that has no operator and declares no enum, and in the guard of an arm.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test condition_kind_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, eval_passes};
use common::{require_mindc, scratch_dir};

use std::process::Command;

/// `mindc check` of the one file: the exit status and the output.
fn check(stem: &str, source: &str) -> (i32, String) {
    let dir = scratch_dir("condition_kind").join(stem);
    std::fs::create_dir_all(&dir).expect("a folder");
    std::fs::write(dir.join("main.mind"), source).expect("write the program");
    let out = Command::new(require_mindc())
        .args(["check", "--no-fmt", "main.mind"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc check");
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code().unwrap_or(-1), log)
}

/// No operator and no enum stands in these programs; the condition is on line `line`.
fn refused(stem: &str, source: &str, line: usize) {
    let (status, log) = check(stem, source);
    assert_eq!(status, 1, "{stem}: {log}");
    assert!(log.contains("E2001"), "{stem}: E2001 is absent\n{log}");
    let place = format!("main.mind:{line}:");
    assert!(log.contains(&place), "{stem}: {place} is absent\n{log}");
    let reports = log.matches("::E2").count();
    assert_eq!(reports, 1, "{stem}: one report for one place\n{log}");
}

/// `body` is line 2 of `main`, behind `decls` of one line.
fn in_main(decls: &str, body: &str) -> String {
    format!("{decls}\nfn main() -> i64 {{\n{body}\nreturn 8;\n}}\n")
}

#[test]
fn a_name_of_an_option_is_no_condition() {
    let none = "let o: Option<i64> = None;";
    for (stem, body) in [
        ("if_typed", format!("{none} if o {{ return 7; }}")),
        (
            "if_untyped",
            "let o = Some(0); if o { return 7; }".to_string(),
        ),
        (
            "else_if",
            format!("{none} if false {{ return 6; }} else if o {{ return 7; }}"),
        ),
        ("while", format!("{none} while o {{ return 7; }}")),
        ("assert", format!("{none} assert o;")),
        (
            "if_value",
            format!("{none} let r: i64 = if o {{ 7 }} else {{ 8 }}; return r;"),
        ),
        (
            "result",
            "let r: Result<i64, i64> = Err(1); if r { return 7; }".to_string(),
        ),
        (
            "tuple",
            "let t: (i64, i64) = (0, 0); if t { return 7; }".to_string(),
        ),
    ] {
        refused(stem, &in_main("", &body), 3);
    }
}

#[test]
fn a_parameter_a_part_and_a_call_are_no_condition() {
    let option = "Option<i64>";
    refused(
        "param",
        &format!("\nfn f(o: {option}) -> i64 {{\nif o {{ return 7; }}\nreturn 8;\n}}\n"),
        3,
    );
    let make = format!("fn mk() -> {option} {{ return None; }}");
    refused("call", &in_main(&make, "if mk() { return 7; }"), 3);
    let holder = format!("struct H {{ f: {option} }}");
    let field = "let h: H = H { f: None }; if h.f { return 7; }";
    refused("field", &in_main(&holder, field), 3);
    let element = "let l: array<Option<i64>> = [None]; if l[0] { return 7; }";
    refused("element", &in_main("", element), 3);
    let constant = format!("const C: {option} = None;");
    let (status, log) = check("constant", &in_main(&constant, "if C { return 7; }"));
    assert_eq!(status, 1, "constant: {log}");
    assert!(log.contains("E2001"), "constant: {log}");
    assert!(log.contains("main.mind:3:"), "constant: the place\n{log}");
}

/// The names of a pattern stand in the guard with the types of their parts.
#[test]
fn a_guard_is_a_condition() {
    let outer = "let o: Option<i64> = None; let k: i64 = 1;\n\
                 match k { _ if o => 7, _ => 8, }";
    refused(
        "guard_name",
        &format!("\nfn main() -> i64 {{\n{outer}\n}}\n"),
        4,
    );
    let bound = "let w: Option<Option<i64>> = Some(None);\n\
                 match w { Some(o) if o => 7, _ => 8, }";
    refused(
        "guard_part",
        &format!("\nfn main() -> i64 {{\n{bound}\n}}\n"),
        4,
    );
}

/// The end of a range and an index are places of a number too, in a module that has nothing else.
#[test]
fn an_option_is_no_range_and_no_index() {
    let range = "let o: Option<i64> = Some(2); for i in 0..o { return 7; }";
    refused("range", &in_main("", range), 3);
    let index = "let o: Option<i64> = Some(1); let l: array<i64> = [7, 8]; return l[o];";
    let (status, log) = check("index", &in_main("", index));
    assert_eq!(status, 1, "index: {log}");
    assert!(log.contains("E2005"), "index: {log}");
}

const DECLS: &str = "type Flag = bool;\n\
    enum E { X, Y }\n\
    enum Option2 { None2, Some2 }\n\
    fn same<T>(x: T) -> T { return x; }\n\
    fn yes(flag: Flag) -> i64 { if flag { return 7; } return 8; }\n";

/// What a condition took and keeps: a `bool` under another name, a number and a plain enum, in a
/// name that hides an `Option` too.
#[test]
fn a_condition_that_is_right_stays() {
    let rows = [
        ("alias", "return yes(true);", 7),
        (
            "shadow",
            "let o: Option<i64> = None; let o: bool = false; if o { return 7; } return 8;",
            8,
        ),
        (
            "inner",
            "let o: Option<i64> = Some(1); match o { Some(o) if o > 0 => 7, _ => 8, }",
            7,
        ),
        (
            "guard_bool",
            "let w: Option<bool> = Some(true); match w { Some(o) if o => 7, _ => 8, }",
            7,
        ),
        ("generic", "if same(false) { return 7; } return 8;", 8),
        ("number", "let n: i64 = 2; if n { return 7; } return 8;", 7),
        ("first", "let e: E = E::X; if e { return 7; } return 8;", 8),
        (
            "second",
            "let e: E = E::Y; while e { return 7; } return 8;",
            7,
        ),
        (
            "own",
            "let o: Option2 = Option2::None2; if o { return 7; } return 8;",
            8,
        ),
    ];
    for (stem, body, value) in rows {
        let main = format!("{DECLS}fn score() -> i64 {{ {body} }}");
        assert_both(stem, &main, &[], value);
    }
}

/// The same with no operator and no enum in the file.
#[test]
fn a_condition_without_an_operator_stays() {
    for (stem, body) in [
        ("bool_name", "let b: bool = false; if b { return 7; }"),
        ("number_name", "let n: i64 = 0; while n { return 7; }"),
        ("call", "if flag() { return 7; }"),
        ("unknown", "let v = __mind_load_i64(0); if v { return 7; }"),
    ] {
        let source = in_main("fn flag() -> bool { return false; }", body);
        let (status, log) = check(stem, &source);
        assert_eq!(status, 0, "{stem}: {log}");
    }
}

/// A written tuple of one is its element in each condition, at any depth and in parentheses. Each
/// row is a body behind `let x: i64 = 1;` with its value; each form has both truth values.
const ONE_TUPLE_CONDITIONS: &[(&str, i64)] = &[
    ("if (x == 1,) { return 4; } return 5;", 4),
    ("if (x == 2,) { return 4; } return 5;", 5),
    ("if ((x == 1,)) { return 4; } return 5;", 4),
    ("if ((x == 2,)) { return 4; } return 5;", 5),
    ("if ((x == 1,),) { return 4; } return 5;", 4),
    ("if ((x == 2,),) { return 4; } return 5;", 5),
    ("if !(x == 1,) { return 4; } return 5;", 5),
    ("if !(x == 2,) { return 4; } return 5;", 4),
    ("if !((x == 2,)) { return 4; } return 5;", 4),
    ("if (x == 1,) && x < 3 { return 4; } return 5;", 4),
    ("if (x == 2,) && x < 3 { return 4; } return 5;", 5),
    ("if x < 3 && (x == 1,) { return 4; } return 5;", 4),
    ("if x < 3 && (x == 2,) { return 4; } return 5;", 5),
    ("if ((x == 1,)) && x < 3 { return 4; } return 5;", 4),
    ("if (x == 1,) || x > 3 { return 4; } return 5;", 4),
    ("if (x == 2,) || x > 3 { return 4; } return 5;", 5),
    ("if x > 3 || (x == 1,) { return 4; } return 5;", 4),
    ("if x > 3 || (x == 2,) { return 4; } return 5;", 5),
    (
        "let mut n: i64 = x + 4; while (n > 3,) { n = n - 1; } return n;",
        3,
    ),
    ("while (x > 3,) { return 4; } return 5;", 5),
    ("let y: i64 = if (x == 1,) { 4 } else { 5 }; return y;", 4),
    ("let y: i64 = if ((x == 2,)) { 4 } else { 5 }; return y;", 5),
    ("assert ((x == 1,)); return 3;", 3),
    (
        "match x { n if (n == 1,) => { return 4; }, _ => { return 5; } } return 0;",
        4,
    ),
    (
        "match x { n if (n == 2,) => { return 4; }, _ => { return 5; } } return 0;",
        5,
    ),
    (
        "let y: i64 = match x { n if (n == 1,) => 4, _ => 5 }; return y;",
        4,
    ),
    (
        "let y: i64 = match x { n if (n == 2,) => 4, _ => 5 }; return y;",
        5,
    ),
];

/// `score()` is 1 when each row has its value, else 10 and the number of the first wrong row.
#[test]
fn a_written_tuple_of_one_is_its_element_in_each_condition() {
    let (mut main, mut calls) = (String::new(), String::new());
    for (at, (body, value)) in ONE_TUPLE_CONDITIONS.iter().enumerate() {
        main += &format!("fn r{at}() -> i64 {{ let x: i64 = 1; {body} }}\n");
        calls += &format!("if r{at}() != {value} {{ return {}; }}\n", at + 10);
    }
    main += &format!("fn score() -> i64 {{\n{calls}return 1;\n}}\n");
    assert_both("one_tuple_conditions", &main, &[], 1);
}

#[test]
fn a_false_assert_of_a_written_tuple_of_one_fails_the_test() {
    let main = "fn score() -> i64 { let x: i64 = 1; assert ((x == 2,)); return 3; }";
    let (ok, log) = eval_passes("one_tuple_assert_false", main, &[], 3);
    assert!(!ok && log.contains("assertion failed"), "{log}");
}

/// A place that declares an `Option` and holds 0 may be tested as `!o` and `o == 0` test it.
#[test]
fn a_null_in_an_option_place_is_a_condition() {
    let main = "fn a() -> i64 { let o: Option<i64> = 0; if o { return 4; } return 3; }\n\
        fn score() -> i64 { if a() == 3 { return 1; } return 2; }";
    assert_both("null_condition", main, &[], 1);
}

/// `assert` reads an enum by its number, as `if` does and as the build does.
#[test]
fn an_assert_of_a_plain_enum_reads_its_number() {
    let main = "enum E { X, Y }\n\
        fn score() -> i64 { let e = E::Y; assert e; return 3; }";
    assert_both("assert_enum", main, &[], 3);
}

/// The written unit is false on both engines, also in parentheses and in a guard.
#[test]
fn the_written_unit_is_false() {
    let main = "fn a() -> i64 { if () { return 4; } return 3; }\n\
        fn b() -> i64 { if (()) { return 4; } return 3; }\n\
        fn c() -> i64 { match 1 { n if () => { return 4; }, _ => { return 3; } } return 0; }\n\
        fn score() -> i64 { if a() == 3 && b() == 3 && c() == 3 { return 1; } return 2; }";
    assert_both("unit_condition", main, &[], 1);
    let fails = "fn score() -> i64 { assert (()); return 3; }";
    let (ok, log) = eval_passes("unit_assert", fails, &[], 3);
    assert!(!ok && log.contains("assertion failed"), "{log}");
}

/// `assert` reads the written tuple of one as `if` does, so the unit and the number 0 in one fail.
#[test]
fn an_assert_of_a_tuple_of_one_that_is_false_fails() {
    for (stem, body) in [("unit_in_one", "((),)"), ("zero_in_one", "(0,)")] {
        let main = format!("fn score() -> i64 {{ assert {body}; return 3; }}");
        let (ok, log) = eval_passes(stem, &main, &[], 3);
        assert!(!ok && log.contains("assertion failed"), "{stem}: {log}");
    }
}
