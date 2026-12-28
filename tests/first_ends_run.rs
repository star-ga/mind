// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call that comes to the end of a function without a value gives the 0 that its warning names,
//! in the MLIR build and in `mindc test`; the native back end gives the same or refuses it by name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test first_ends_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both_true, assert_native_equal_or_refused, check};

/// The text of the warning for an end without a value.
const NO_VALUE: &str = "can come to its end without a value";
const ZERO: &str = "and such a call gives 0";

/// `f(1)` comes to the end of its function on a way that gives no value: it is the 0 that the
/// warning names, whatever stands on that way.
#[test]
fn a_call_without_a_value_gives_the_zero_of_its_warning() {
    let g = "struct Q { a: i64 }\nfn g(n: i64) -> i64 { return n + 60; }\nfn h(n: i64) { if n > 0 { let z: i64 = 6; } }";
    let cut = "if n > 3 { return 9; }";
    let rows = [
        (
            "else_let",
            "i64",
            "if n > 3 { return 9; } else { let k: i64 = n + 100; }".into(),
        ),
        (
            "else_store",
            "i64",
            "let mut s: i64 = 0; if n > 3 { return 9; } else { s = 5; }".into(),
        ),
        (
            "value_beside",
            "i64",
            "if n > 3 { 9 } else { let k: i64 = 7; }".into(),
        ),
        (
            "one_branch",
            "i64",
            format!("let mut s: i64 = 0; {cut} if n > 0 {{ s = 5; }}"),
        ),
        (
            "inner_branch",
            "i64",
            format!(
                "{cut} if n > 0 {{ if n > 9 {{ 3 }} else {{ let k: i64 = 5; }} }} else {{ 4 }}"
            ),
        ),
        ("last_let", "i64", format!("{cut} let k: i64 = 5;")),
        ("block", "i64", format!("{cut} {{ let k: i64 = 66; }}")),
        (
            "region",
            "i64",
            format!("{cut} region {{ let k: i64 = 66; }}"),
        ),
        (
            "arm",
            "i64",
            "match n { 1 => { let k: i64 = 44; } _ => { return 9; } }".into(),
        ),
        // The loops and the stores: `mindc test` has a value of its own for each.
        (
            "last_for",
            "i64",
            format!("{cut} for i in 0..5 {{ let k: i64 = i + 50; }}"),
        ),
        (
            "last_for_each",
            "i64",
            format!("{cut} for x in [3, 4] {{ let k: i64 = x + 50; }}"),
        ),
        (
            "last_while",
            "i64",
            format!("let mut k: i64 = 0; {cut} while k < 5 {{ k = k + 1; }}"),
        ),
        (
            "last_field",
            "i64",
            format!("let q: Q = Q {{ a: 7 }}; {cut} q.a = 66;"),
        ),
        (
            "last_index",
            "i64",
            format!("let mut a: array<i64> = [1, 2]; {cut} a[1] = 44;"),
        ),
        (
            "last_fixed_index",
            "i64",
            format!("let mut a: [i64; 2] = [1, 2]; {cut} a[1] = 44;"),
        ),
        (
            "else_for",
            "i64",
            "let mut s: i64 = 0; if n > 3 { return 9; } else { for i in 0..5 { s = s + i; } }"
                .into(),
        ),
        (
            "branch_for",
            "i64",
            format!("{cut} if n > 0 {{ for i in 0..5 {{ let k: i64 = i + 50; }} }}"),
        ),
        (
            "arm_while",
            "i64",
            "let mut k: i64 = 0; match n { 1 => { while k < 5 { k = k + 1; } } _ => { return 9; } }"
                .into(),
        ),
        (
            "region_for",
            "i64",
            format!("{cut} region {{ for i in 0..5 {{ let k: i64 = i + 50; }} }}"),
        ),
        ("unit", "i64", format!("{cut} ()")),
        (
            "bool_while",
            "bool",
            "let mut k: i64 = 0; if n > 3 { return true; } while k < 5 { k = k + 1; }".into(),
        ),
        (
            "float_for",
            "f64",
            "if n > 3 { return 9.5; } for i in 0..5 { let k: f64 = 2.5; }".into(),
        ),
        (
            "float_field",
            "f64",
            "let q: Q = Q { a: 7 }; if n > 3 { return 9.5; } q.a = 66;".into(),
        ),
        // A name and parentheses for a call that has no value.
        ("name_of_nothing", "i64", format!("let u = h(n); {cut} u")),
        (
            "name_of_a_name",
            "i64",
            format!("let u = h(n); let w = u; {cut} w"),
        ),
        (
            "name_in_a_branch",
            "i64",
            "let u = h(n); if n > 3 { return 9; } else { u }".into(),
        ),
        (
            "name_in_an_arm",
            "i64",
            "let u = h(n); match n { 1 => u, _ => { return 9; } }".into(),
        ),
        // A part of a `let` with more names is a name too.
        (
            "part_in_a_branch",
            "i64",
            "let (a, b) = (h(n), 3); if n > 3 { return b; } else { a }".into(),
        ),
        (
            "part_of_a_name",
            "i64",
            "let u = h(n); let (a, b) = (u, 3); if n > 3 { return b; } a".into(),
        ),
        (
            "second_part",
            "i64",
            "let (a, b) = (3, h(n)); if n > 3 { return a; } b".into(),
        ),
        (
            "name_of_a_part",
            "i64",
            "let (a, b) = (h(n), 3); let c = a; if n > 3 { return b; } c".into(),
        ),
        ("in_parentheses", "i64", format!("{cut} (h(n))")),
        (
            "branch_in_parentheses",
            "i64",
            format!("{cut} (if n > 0 {{ h(n) }} else {{ h(3) }})"),
        ),
        (
            "after_a_call",
            "i64",
            format!("{cut} g(n); let k: i64 = 5;"),
        ),
        (
            "after_a_branch",
            "i64",
            format!("{cut} if n > 0 {{ g(n) }} else {{ 4 }} let k: i64 = 5;"),
        ),
        ("call_of_nothing", "i64", format!("{cut} h(n)")),
        (
            "bool",
            "bool",
            "if n > 3 { return true; } else { let k: bool = true; }".into(),
        ),
        (
            "small",
            "u8",
            "if n > 3 { return 9; } else { let k: u8 = 7; }".into(),
        ),
        (
            "float",
            "f64",
            "if n > 3 { return 9.5; } else { let k: f64 = 7.5; }".into(),
        ),
    ];
    for (name, of, body) in rows {
        let main = format!(
            "{g}\nfn f(n: i64) -> {of} {{ {body} }}\nfn score() -> i64 {{\n let r: {of} = f(1);\n \
             if r as i64 == 0 {{ return 1; }}\n return 0;\n}}\n"
        );
        let stem = format!("first_end_{name}");
        let (status, said) = check(&stem, &main, &[]);
        assert!(
            status == 0 && said.contains(NO_VALUE) && said.contains(ZERO),
            "{stem}:\n{said}"
        );
        assert_both_true(&stem, &main, &[]);
        assert_native_equal_or_refused(&stem, &main, &[]);
    }
}

/// The same in a program of two files, in the file that is run and in the one that it imports.
#[test]
fn a_call_without_a_value_gives_zero_in_each_file_of_a_program() {
    const H: &str = "fn h(n: i64) { if n > 0 { let z: i64 = 6; } }\n";
    let score = "fn score() -> i64 { if f(1) == WANT { return 1; } return 0; }\n";
    for (name, body, want) in [
        (
            "first_part",
            "let (a, b) = (h(n), 3); if n > 3 { return b; } a",
            0,
        ),
        (
            "second_part",
            "let (a, b) = (3, h(n)); if n > 3 { return a; } b",
            0,
        ),
        (
            "part_in_a_branch",
            "let (a, b) = (h(n), 3); if n > 3 { return b; } else { a }",
            0,
        ),
        ("call_of_nothing", "if n > 3 { return 9; } h(n)", 0),
        ("in_parentheses", "if n > 3 { return 9; } (h(n))", 0),
        (
            "name_of_nothing",
            "let u = h(n); if n > 3 { return 9; } u",
            0,
        ),
        ("arm", "match n { 1 => h(n), _ => 9 }", 0),
        // The twins: a value stays.
        (
            "part_of_a_value",
            "let (a, b) = (9, n + 60); if n > 3 { return a; } b",
            61,
        ),
        ("arm_of_a_value", "match n { 1 => n + 60, _ => 9 }", 61),
    ] {
        let score = score.replace("WANT", &want.to_string());
        let f = format!("{H}pub fn f(n: i64) -> i64 {{ {body} }}\n");
        let of_main = format!("import util;\n{f}{score}");
        let of_module = format!("import util;\n{score}");
        for (place, main, util) in [
            ("main", &of_main, "pub fn k() -> i64 { return 1; }\n"),
            ("module", &of_module, f.as_str()),
        ] {
            let stem = format!("first_end_two_files_{name}_{place}");
            let modules = &[("util", util)];
            let (status, said) = check(&stem, main, modules);
            assert_eq!(status, 0, "{stem}:\n{said}");
            assert_eq!(said.contains(ZERO), want == 0, "{stem}:\n{said}");
            assert_both_true(&stem, main, modules);
        }
    }
}

/// Without a result type the read of such a call is warned, and it is the same 0.
#[test]
fn a_read_of_a_function_without_a_result_type_gives_the_zero_of_its_warning() {
    for (name, body) in [
        (
            "else_let",
            "if n > 3 { return 9; } else { let k: i64 = 5; }",
        ),
        (
            "store",
            "let mut s: i64 = 0; if n > 3 { return 9; } if n > 0 { s = 5; }",
        ),
        (
            "for",
            "if n > 3 { return 9; } for i in 0..4 { let k: i64 = i + 7; }",
        ),
        (
            "while",
            "let mut k: i64 = 0; if n > 3 { return 9; } while k < 4 { k = k + 1; }",
        ),
        (
            "index",
            "let mut a: array<i64> = [1, 2]; if n > 3 { return 9; } a[1] = 44;",
        ),
    ] {
        let main = format!("fn f(n: i64) {{ {body} }}\nfn score() -> i64 {{ return f(1) + 1; }}\n");
        let stem = format!("first_read_{name}");
        let (status, said) = check(&stem, &main, &[]);
        assert!(status == 0 && said.contains(ZERO), "{stem}:\n{said}");
        assert_both_true(&stem, &main, &[]);
    }
}

/// A way without a value is no second type of the result: the value of the other way stays what it
/// is, in the file that is run and in one that it imports.
#[test]
fn a_way_without_a_value_leaves_the_type_of_the_other_way() {
    let score = "fn score() -> i64 {\n match f(5) { Some(v) => { return v - 4; } None => { return 9; } }\n}\n";
    for (name, of) in [("undeclared", ""), ("declared", "-> Option<i64> ")] {
        let body = "{ if n > 0 { return Some(n); } let q: i64 = n; }";
        let f = format!("pub fn f(n: i64) {of}{body}\n");
        let far = format!("import util;\n{score}");
        assert_both_true(&format!("first_type_{name}"), &format!("{f}{score}"), &[]);
        assert_both_true(&format!("first_type_{name}_far"), &far, &[("util", &f)]);
    }
}

/// The twins: the last expression is the value, and a `;` behind it drops nothing in this release.
/// Its warning names the `;` and says no value.
#[test]
fn a_way_that_ends_in_an_expression_gives_its_value() {
    let g = "fn g(n: i64) -> i64 { return n + 60; }";
    for (name, body, warned) in [
        ("tail", "if n > 3 { 9 } else { n + 60 }", false),
        (
            "return",
            "if n > 3 { return 9; } else { let k: i64 = n + 60; return k; }",
            false,
        ),
        (
            "let_then_value",
            "if n > 3 { return 9; } let k: i64 = n + 60; k",
            false,
        ),
        (
            "loop_then_value",
            "let mut k: i64 = 0; if n > 3 { return 9; } while k < 61 { k = k + 1; } k",
            false,
        ),
        (
            "name_of_a_value",
            "let u = if n > 0 { 61 } else { 4 }; if n > 3 { return 9; } u",
            false,
        ),
        (
            "part_of_a_value",
            "let (a, b) = (n + 60, 9); if n > 3 { return b; } a",
            false,
        ),
        ("in_parentheses", "if n > 3 { return 9; } (n + 60)", false),
        ("semicolon", "if n > 3 { return 9; } else { g(n); }", true),
        ("semicolon_value", "if n > 3 { 9 } else { n + 60; }", true),
    ] {
        let main = format!(
            "{g}\nfn f(n: i64) -> i64 {{ {body} }}\nfn score() -> i64 {{\n \
             if f(1) == 61 && f(4) == 9 {{ return 1; }}\n return 0;\n}}\n"
        );
        let stem = format!("first_value_{name}");
        let (status, said) = check(&stem, &main, &[]);
        assert_eq!(status, 0, "{stem}:\n{said}");
        assert_eq!(said.contains(NO_VALUE), warned, "{stem}:\n{said}");
        assert!(!said.contains(ZERO), "{stem}:\n{said}");
        assert_eq!(
            said.contains("a `;` stands behind"),
            warned,
            "{stem}:\n{said}"
        );
        assert_both_true(&stem, &main, &[]);
        assert_native_equal_or_refused(&stem, &main, &[]);
    }
}
