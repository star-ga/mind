// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `match` or a block that is a statement ends at its `}`, as an `if` does.
//!
//! `-a` on the next line is a value of its own. The compiler used to read `match c { .. } - a`
//! over the line end, with no message: the body gave the wrong value, or 0.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::legs;

const TARGET: &str = "block_then_next_line";

/// The body of `run`, where `a` starts at 3 and `c` is 1, and its value.
const ROWS: &[(&str, &str, i64)] = &[
    // The row was wrong before.
    (
        "match_minus",
        "match c { 1 => { a = 4; } _ => { a = 5; } }\n    -a",
        -4,
    ),
    (
        "match_values_minus",
        "match c { 1 => 4, _ => 5 }\n    -a",
        -3,
    ),
    ("match_minus_one", "match c { 1 => 4, _ => 5 }\n    - 1", -1),
    (
        "match_minus_call",
        "match c { 1 => 4, _ => 5 }\n    -id(a)",
        -3,
    ),
    (
        "match_note_minus",
        "match c { 1 => 4, _ => 5 } // a word\n\n    -a",
        -3,
    ),
    ("match_reference", "match c { 1 => 4, _ => 5 }\n    &a", 3),
    ("block_minus", "{ a = 4; }\n    -a", -4),
    ("block_value_minus", "{ 4 }\n    -a", -3),
    (
        "inner_list",
        "let b: i64 = {\n        match c { 1 => { a = 4; } _ => {} }\n        -a\n    };\n    b",
        -4,
    ),
    (
        "if_without_else_in_braces",
        "let b: i64 = {\n        if c > 0 { a = 4; }\n        -a\n    };\n    b",
        -4,
    ),
    (
        "arm_block",
        "match c { 1 => { { a = 4; }\n        -a } _ => 9 }",
        -4,
    ),
    // The row was right before and stays so.
    ("if_minus", "if c > 0 { a = 4; }\n    -a", -4),
    ("region_minus", "region { a = 4; }\n    -a", -4),
    (
        "semicolon",
        "match c { 1 => { a = 4; } _ => {} };\n    -a",
        -4,
    ),
    (
        "bracket",
        "match c { 1 => { a = 4; } _ => {} }\n    (a + 1)",
        5,
    ),
    ("plus_goes_on", "match c { 1 => 4, _ => 5 }\n    + 10", 14),
    (
        "and_goes_on",
        "if match c { 1 => true, _ => false }\n    && a == 3 { return 1; }\n    0",
        1,
    ),
    (
        "a_value_goes_on",
        "let b: i64 = match c { 1 => 4, _ => 5 }\n    - a;\n    b",
        1,
    ),
    (
        "a_return_goes_on",
        "return match c { 1 => 4, _ => 5 }\n    - a;",
        1,
    ),
    (
        "an_operand_goes_on",
        "a + match c { 1 => 4, _ => 5 }\n    - 1",
        6,
    ),
    ("brackets_go_on", "(match c { 1 => 4, _ => 5 }\n    - a)", 1),
    ("a_name_goes_on", "a\n    - 1", 2),
];

fn function(name: &str, body: &str) -> String {
    format!("fn {name}(c: i64) -> i64 {{\n    let mut a: i64 = 3;\n    {body}\n}}\n")
}

const ID: &str = "fn id(v: i64) -> i64 { return v; }\n";

#[test]
fn each_body_has_the_value_of_its_last_line() {
    assert!(!ROWS.is_empty());
    let mut wrong = Vec::new();
    for (name, body, want) in ROWS {
        let run = format!("{ID}{}", function("run", body));
        let test = format!(
            "{run}#[test]\nfn t() {{\n    let r: i64 = run(1);\n    assert r == {want};\n}}\n"
        );
        let (rc, out) = legs::check(TARGET, name, &run);
        if rc != 0 {
            wrong.push(format!("{name}: check {rc}\n{out}"));
        }
        let (rc, out) = legs::eval_test(TARGET, name, &test);
        if rc != 0 || !out.contains("1 passed; 0 failed") {
            wrong.push(format!("{name}: want {want}, status {rc}\n{out}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The MLIR executable of all rows together: `main` counts the rows with the right value.
#[test]
fn each_body_has_that_value_in_the_executable() {
    let mut src = ID.to_string();
    let mut main = String::from("fn main() -> i64 {\n    let mut right: i64 = 0;\n");
    for (i, (_, body, want)) in ROWS.iter().enumerate() {
        src += &function(&format!("run{i}"), body);
        main += &format!("    if run{i}(1) == {want} {{ right = right + 1; }}\n");
    }
    src += &format!("{main}    return right;\n}}\n");
    if let Some(code) = legs::mlir_exit(TARGET, "rows", &src) {
        assert_eq!(code as usize, ROWS.len(), "rows with the right value");
    }
}

/// The formatter keeps two statements, and a second pass changes nothing.
#[test]
fn the_formatter_keeps_both_statements() {
    let config = libmind::project::MindcraftFormatConfig::default();
    let source = "fn f(a: i64) -> i64 {\n    match a {\n        1 => 4,\n        _ => 5,\n    }\n    -a\n}\n";
    let once = libmind::fmt::format_source(source, &config).expect("formatted");
    assert_eq!(once, source.replace("    }\n    -a", "    };\n    -a"));
    let twice = libmind::fmt::format_source(&once, &config).expect("formatted again");
    assert_eq!(once, twice);
}
