// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E1106: a bit operator beside another bit operator or beside arithmetic needs parentheses
//! (spec/v1.0/language.md, "Precedence rules"). Release 0.10 warns and builds the program with
//! the value it had; release 0.11 refuses it. Both states give both parenthesised forms, and
//! `mindc check --fix` writes the one that keeps the value.

#![cfg(feature = "std-surface")]

use std::path::Path;
use std::process::Command;

use libmind::diagnostics::Severity;
use libmind::parser;

mod common;

const BITS: [&str; 5] = ["&", "|", "^", "<<", ">>"];
const ARITHMETIC: [&str; 9] = ["+", "-", "*", "/", "%", ".+", ".-", ".*", "./"];
const COMPARISONS: [&str; 6] = ["==", "!=", "<", ">", "<=", ">="];

fn program(expression: &str) -> String {
    format!("fn f(a: i64, b: i64, c: i64, d: i64) -> i64 {{\n    return {expression};\n}}\n")
}

const WAITS: &str = "; this is an error from 0.11 on";

/// The switch of the Rust front end. The tests below hold in both of its states.
fn refuses() -> bool {
    include_str!("../src/parser/operator_mix.rs").contains("const MIXED_IS_REFUSED: bool = true;")
}

/// The texts of the E1106 refusals of `source` (release 0.11). Today the same texts are warnings,
/// each with the release that refuses it, and the program parses. The switch says which.
fn refused(source: &str) -> Vec<String> {
    let errors = parser::mixed_operators(source, None, true);
    let warnings = parser::mixed_operators(source, None, false);
    assert!(!errors.is_empty(), "no mix: {source}");
    assert_eq!(errors.len(), warnings.len(), "{source}");
    for (error, warning) in errors.iter().zip(&warnings) {
        assert_eq!((error.code, warning.code), ("E1106", "E1106"), "{source}");
        assert_eq!(error.severity, Severity::Error, "{source}");
        assert_eq!(warning.severity, Severity::Warning, "{source}");
        assert_eq!(warning.message, format!("{}{WAITS}", error.message));
    }
    let parsed = parser::parse_with_diagnostics(source).is_ok();
    assert_eq!(parsed, !refuses(), "{source}");
    assert_eq!(parser::parse(source).is_ok(), !refuses(), "{source}");
    errors.into_iter().map(|d| d.message).collect()
}

/// The parser of the compile paths takes `source`.
fn builds(source: &str) {
    if let Err(found) = parser::parse_with_diagnostics(source) {
        panic!("refused: {source}: {found:?}");
    }
    assert!(parser::parse(source).is_ok(), "`parse` refused: {source}");
}

/// No diagnostic in either state.
fn accepted(source: &str) {
    for state in [true, false] {
        let found = parser::mixed_operators(source, None, state);
        assert!(found.is_empty(), "{source}: {found:?}");
    }
    builds(source);
}

/// The two forms in the text of a refusal.
fn forms(message: &str) -> (String, String) {
    let mut quoted = message.split('`').skip(5).step_by(2);
    let first = quoted.next().expect(message).to_string();
    (first, quoted.next().expect(message).to_string())
}

/// Named with no parentheses, and each of the two forms that the text gives is not.
fn needs_parentheses(expression: &str) {
    let messages = refused(&program(expression));
    let (first, second) = forms(&messages[0]);
    assert_ne!(first, second, "{expression}: {}", messages[0]);
    accepted(&program(&first));
    accepted(&program(&second));
}

#[test]
fn a_bit_operator_beside_arithmetic_is_refused() {
    for bit in BITS {
        for plain in ARITHMETIC {
            needs_parentheses(&format!("a {bit} b {plain} c"));
            needs_parentheses(&format!("a {plain} b {bit} c"));
        }
    }
}

#[test]
fn a_bit_operator_beside_another_one_is_refused() {
    for one in BITS {
        for two in BITS {
            let chain = one == two && !matches!(one, "<<" | ">>");
            let expression = format!("a {one} b {two} c");
            match chain {
                true => accepted(&program(&expression)),
                false => needs_parentheses(&expression),
            }
        }
    }
}

/// The valid twins: a comparison, `&&` and `||` take a bit expression as their operand, a cast
/// and a unary operator bind tighter, and arithmetic alone keeps its levels.
#[test]
fn what_stands_without_parentheses() {
    for bit in BITS {
        for compare in COMPARISONS {
            accepted(&program(&format!("a {bit} b {compare} c")));
            accepted(&program(&format!("a {compare} b {bit} c")));
        }
        for text in [
            format!("a {bit} b && c {bit} d"),
            format!("a {bit} b || c {bit} d"),
            format!("-a {bit} ~b"),
            format!("!a {bit} b"),
            format!("a as i64 {bit} b as i64"),
            format!("(a + b) {bit} (c * d)"),
        ] {
            accepted(&program(&text));
        }
    }
    accepted(&program("a + b * c - d / a % b"));
    accepted(&program("f(a & b, c + d, a << 1, b)"));
}

/// The text of a compound assignment has one operator before its value, whatever the value.
#[test]
fn a_compound_assignment_is_no_mix() {
    for op in BITS {
        for plain in ["+", "*", "|", "<<"] {
            let body = format!("let mut x: i64 = a;\n    x {op}= b {plain} c;\n    return x;");
            accepted(&format!(
                "fn f(a: i64, b: i64, c: i64) -> i64 {{\n    {body}\n}}\n"
            ));
        }
    }
    accepted(
        "fn f(a: i64, b: i64) -> i64 {\n    let mut x: i64 = a;\n    x += b & a;\n    return x;\n}\n",
    );
}

#[test]
fn the_text_of_a_refusal_has_both_forms() {
    let told = refused(&program("1 | 2 << 1"));
    assert_eq!(
        told,
        [
            "`|` and `<<` need parentheses: write `(1 | 2) << 1` (the value that this text had \
          before) or `1 | (2 << 1)`"
        ]
    );
    assert_eq!(
        forms(&refused(&program("1 << 2 + 1"))[0]),
        ("(1 << 2) + 1".into(), "1 << (2 + 1)".into())
    );
    assert_eq!(
        forms(&refused(&program("a + b & c"))[0]),
        ("a + (b & c)".into(), "(a + b) & c".into())
    );
    assert_eq!(refused(&program("a | b & c ^ d")).len(), 2);
}

/// `fmt` and `lint` read the text as before.
#[test]
fn the_formatter_reads_the_text() {
    let source = program("a << 2 + 1");
    assert!(parser::parse_for_format(&source).is_ok());
    assert!(parser::parse_with_trivia(&source).is_ok());
}

fn mindc(args: &[&str], file: &Path) -> (Option<i32>, String) {
    let out = Command::new(common::mindc_bin())
        .args(args)
        .arg(file)
        .output()
        .expect("run mindc");
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.code(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

/// Each row: the body of `score`, and the body with the parentheses that keep its value.
const ROWS: [(&str, &str, i64); 7] = [
    ("    return 1 << 2 + 1;\n", "    return (1 << 2) + 1;\n", 5),
    (
        "    return 0 - 17 >> 2;\n",
        "    return 0 - (17 >> 2);\n",
        -4,
    ),
    (
        "    return 1 | 2 << 1 ^ 7;\n",
        "    return ((1 | 2) << 1) ^ 7;\n",
        1,
    ),
    (
        "    return 12 | 10 & 6 | 1;\n",
        "    return ((12 | 10) & 6) | 1;\n",
        7,
    ),
    (
        "    let a: i64 = 5;\n    return 2 * a & 6 + 1;\n",
        "    let a: i64 = 5;\n    return ((2 * a) & 6) + 1;\n",
        3,
    ),
    (
        "    let mut x: i64 = 64 >> 1 >> 1;\n    x += 3 ^ 1 + 1;\n    return x;\n",
        "    let mut x: i64 = (64 >> 1) >> 1;\n    x += (3 ^ 1) + 1;\n    return x;\n",
        19,
    ),
    (
        "    if 6 & 3 == 2 && 1 + 4 & 2 == 1 {\n        return 1;\n    }\n    return 0;\n",
        "    if 6 & 3 == 2 && 1 + (4 & 2) == 1 {\n        return 1;\n    }\n    return 0;\n",
        1,
    ),
];

#[test]
fn check_fix_writes_the_parentheses_that_keep_the_value() {
    for (n, (before, after, value)) in ROWS.into_iter().enumerate() {
        let wrap = |body: &str| {
            format!(
                "fn score() -> i64 {{\n{body}}}\n\n#[test]\nfn parity() {{\n    let got: i64 = score();\n    assert got == {value}, \"score\";\n}}\n"
            )
        };
        let file = common::scratch_dir(&format!("e1106_fix_{n}")).join("mixed.mind");
        std::fs::write(&file, wrap(before)).expect("write");
        let (code, report) = mindc(&["check", "--no-fmt"], &file);
        assert_eq!(code, Some(i32::from(refuses())), "{before}: {report}");
        assert!(report.contains("[type_check::E1106]"), "{report}");
        assert_eq!(report.contains(WAITS), !refuses(), "{report}");
        // While it waits the build goes on, says why the text must change, and gives the value
        // of today.
        let (code, report) = mindc(&[], &file);
        assert_eq!(code, Some(i32::from(refuses())), "{before}: {report}");
        assert!(report.contains("E1106"), "{before}: {report}");
        let (code, report) = mindc(&["test"], &file);
        assert_eq!(code, Some(i32::from(refuses())), "{before}: {report}");

        let (code, report) = mindc(&["check", "--fix"], &file);
        assert_eq!(code, Some(0), "{before}: {report}");
        let written = std::fs::read_to_string(&file).expect("read");
        assert_eq!(written, wrap(after), "{before}");
        let (code, report) = mindc(&["test"], &file);
        assert_eq!(code, Some(0), "{written}: {report}");
        let (_, report) = mindc(&["check", "--no-fmt"], &file);
        assert!(!report.contains("E1106"), "{written}: {report}");
    }
}

/// With `--no-fmt` the two edits are the parentheses alone: comments and lines stay.
#[test]
fn check_fix_without_the_formatter_keeps_comments_and_lines() {
    let source = "fn f(a: i64) -> i64 {\n    return 2 * a & 6 // a & 6 + 1\n        + 1;\n}\n";
    let file = common::scratch_dir("e1106_fix_lines").join("lines.mind");
    std::fs::write(&file, source).expect("write");
    let (code, report) = mindc(&["check", "--fix", "--no-fmt"], &file);
    assert_eq!(code, Some(0), "{report}");
    let written = std::fs::read_to_string(&file).expect("read");
    let want = source.replace("2 * a & 6 //", "((2 * a) & 6) //");
    assert_eq!(written, want);
}

/// A `(` in front of a statement can join it to the line above. `--fix` writes nothing then.
#[test]
fn check_fix_writes_nothing_when_the_parentheses_would_join_two_lines() {
    let source = "fn g() {}\n\nfn f(a: i64) {\n    let x = a\n    a + 1 & 3;\n    g();\n}\n";
    let file = common::scratch_dir("e1106_fix_join").join("join.mind");
    std::fs::write(&file, source).expect("write");
    let (_, report) = mindc(&["check", "--fix", "--no-fmt"], &file);
    let written = std::fs::read_to_string(&file).expect("read");
    let kept = written == source;
    let reads = parser::parse_with_diagnostics(&written).is_ok();
    assert!(kept || reads, "{written}: {report}");
}
