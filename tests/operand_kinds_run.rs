// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two operand forms that gave a value without a sign. A number that a name keeps after a text
//! was added to it is an address, and printing it wrote another number at each run: a warning at
//! the text away from the straight line of `main`. An `Option` and a `Result` are records, so `o == 0` said "not `None`" for `None`: E2005,
//! as for the other operators on them.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test operand_kinds_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, check, eval_passes};

const DECLS: &str = "struct R { n: i64 }\n\
    fn find(k: i64) -> Option<i64> { if k > 0 { return Some(k); } return None; }\n\
    fn res(k: i64) -> Result<i64, i64> { if k > 0 { return Ok(k); } return Err(k); }\n\
    fn text() -> String { return \"ab\"; }\n\
    fn gap(r: R, q: String) -> i64 { return r.n - q; }\n";

/// The line of `score`, the only line of its body after the declarations.
fn line() -> usize {
    DECLS.lines().count() + 1
}

/// `check` of the body gives `code` at the line of the body, at the column of the last `at`.
fn refused(stem: &str, body: &str, code: &str, at: Option<&str>) {
    let main = format!("{DECLS}fn score() -> i64 {{ {body} }}");
    let (status, log) = check(stem, &main, &[]);
    assert_eq!(status, i32::from(code != "value_change"), "{stem}: {log}");
    assert!(log.contains(code), "{stem}: {code} is absent\n{log}");
    let mut place = format!("main.mind:{}:", line());
    if let Some(at) = at {
        let text = main.lines().last().unwrap_or_default();
        let column = text.rfind(at).expect("the place stands in the body") + 1;
        place += &format!("{column}:");
    }
    assert!(log.contains(&place), "{stem}: {place} is absent\n{log}");
}

fn right(stem: &str, rows: &[(&str, i64)]) {
    let (mut main, mut calls) = (DECLS.to_string(), String::new());
    for (at, (body, value)) in rows.iter().enumerate() {
        main += &format!("fn r{at}() -> i64 {{ {body} }}\n");
        calls += &format!("if r{at}() != ({value}) {{ return {}; }}\n", at + 10);
    }
    main += &format!("fn score() -> i64 {{\n{calls}return 1;\n}}\n");
    assert_build(stem, &main, &[], 1);
}

/// The text that is added is `s`, the last one in each body.
#[test]
fn a_number_that_keeps_a_sum_with_a_text_warns_outside_main() {
    let start = "let s = \"ab\"; let mut n = 0;";
    for (stem, body) in [
        ("store", "n = n + s; print(n);"),
        ("compound", "n += s; print(n);"),
        ("text_first", "n = s + n; print(n);"),
        ("other_name", "n = 1 + s; print(n);"),
        ("loop", "for i in 0..2 { n = n + s; } print(n);"),
        ("more", "n = n + s; print(n + 1);"),
        ("line", "n = n + s; println(n);"),
        ("product", "n = n + s; return n % 100;"),
        ("let_sum", "let m = 1 + s; print(m);"),
        ("let_text_first", "let m = s + n; print(m);"),
        ("no_alignment", "let p = s + 8; print(p % 10);"),
        ("from_a_number", "print(1 - s);"),
    ] {
        let body = format!("{start} {body} return 0;");
        refused(stem, &body, "value_change", None);
    }
    for (stem, body) in [
        ("typed", "let mut n: i64 = 0; n = n + s; print(n);"),
        (
            "field",
            "let mut r = R { n: 1 }; r.n = r.n + s; print(r.n);",
        ),
        (
            "element",
            "let mut a: array<i64> = [1]; a[0] = a[0] + s; print(a[0]);",
        ),
        ("minus", "let n = 1; print(n - s);"),
        ("minus_store", "let mut n = 9; n = n - s; print(n);"),
    ] {
        let body = format!("let s = \"ab\"; {body} return 0;");
        refused(stem, &body, "value_change", None);
    }
    refused(
        "at_the_text",
        "let mut n = 0; n = n + text(); print(n); return 0;",
        "value_change",
        Some("text()"),
    );
}

/// The text is printed on one way only, so the check can not say that this program does it.
#[test]
fn a_sum_that_is_printed_on_one_way_is_a_warning() {
    let start = "let s = \"ab\"; let mut n = 0;";
    for (stem, body) in [
        ("branch", "if find(1) != None { n = n + s; } print(n);"),
        ("arm", "n = match 1 { 1 => n + s, _ => 0 }; print(n);"),
        (
            "any_element",
            "let mut a: array<i64> = [1, 2]; for i in 0..2 { a[i] = a[i] + s; } print(a[1]);",
        ),
        (
            "element_in_a_branch",
            "let mut a: array<i64> = [1]; a[0] = s + 8; if n > 0 { a[0] = 7; } print(a[0]);",
        ),
    ] {
        let main = format!("{DECLS}fn score() -> i64 {{ {start} {body} return 0; }}");
        let (status, log) = check(stem, &main, &[]);
        assert_eq!(status, 0, "{stem}: {log}");
        let place = format!("main.mind:{}:", line());
        assert!(log.contains(&place), "{stem}: {place} is absent\n{log}");
        assert!(log.contains("type_check::value_change"), "{stem}: {log}");
    }
}

#[test]
fn an_address_that_is_used_as_one_stays() {
    let q = "let q: String = \"abc\";";
    let rows = [
        (
            format!("{q} let mut p: i64 = 0; p = q + 8; return __mind_load_i64(p);"),
            3,
        ),
        (format!("{q} let p: i64 = q + 8; return p - 8 - q;"), 0),
        (format!("{q} let p = q + 8; return p - q;"), 8),
        (format!("{q} let h: i64 = q as i64; return h - q;"), 0),
        (format!("{q} let mut n = 0; n = n + q; n = 7; return n;"), 7),
        (
            format!("{q} let mut n = 0; n = n + string_len(q); return n % 100;"),
            3,
        ),
        (
            format!("{q} let mut a: array<i64> = [0, 5]; a[0] = q + 8; return a[1] * 2;"),
            10,
        ),
        (
            format!("{q} let mut a: array<i64> = [0, 5]; a[0] = q + 8; a[0] = 7; return a[0] * 2;"),
            14,
        ),
        (
            format!("{q} let mut p: i64 = 0; p = q + 8; let m = p % 8; return m * 2;"),
            0,
        ),
        (format!("{q} let p: i64 = q + 3; return p % 8;"), 3),
        (
            format!(
                "{q} let end: i64 = __mind_load_i64(q) + 2; let d = end - q; return d * 0 + 5;"
            ),
            5,
        ),
        (
            format!("{q} let r = R {{ n: q + 8 }}; return gap(r, q) * 1;"),
            8,
        ),
    ];
    let rows: Vec<_> = rows
        .iter()
        .map(|(body, value)| (body.as_str(), *value))
        .collect();
    right("sum_kept", &rows);
}

#[test]
fn an_option_or_a_result_has_no_test_for_the_null() {
    for (stem, body) in [
        (
            "equal",
            "let o = find(0); if o == 0 { return 3; } return 4;",
        ),
        (
            "unequal",
            "let o = find(0); if o != 0 { return 3; } return 4;",
        ),
        ("not", "let o = find(0); if !o { return 3; } return 4;"),
        (
            "zero_first",
            "let o = find(0); if 0 == o { return 3; } return 4;",
        ),
        ("call", "if find(0) == 0 { return 3; } return 4;"),
        (
            "truth",
            "let o = find(0); if o == false { return 3; } return 4;",
        ),
        (
            "own_none",
            "let o: Option<i64> = None; if o == 0 { return 3; } return 4;",
        ),
        (
            "element",
            "let a = [find(0)]; if !a[0] { return 3; } return 4;",
        ),
        (
            "result",
            "let r = res(0); if r == 0 { return 3; } return 4;",
        ),
        (
            "result_not",
            "let r = res(0); if !r { return 3; } return 4;",
        ),
    ] {
        refused(stem, body, "E2005", None);
    }
}

/// The comparisons by parts, and the null in a place that was given one.
#[test]
fn the_comparisons_of_an_option_stay() {
    let rows = [
        ("let o = find(0); if o == None { return 3; } return 4;", 3),
        ("let o = find(0); if None == o { return 3; } return 4;", 3),
        (
            "let o = find(3); if o == Some(3) { return 3; } return 4;",
            3,
        ),
        (
            "let o: Option<i64> = 0; if o == 0 { return 3; } return 4;",
            3,
        ),
    ];
    right("option_parts", &rows);
}

/// A place that declares an `Option` or a `Result` and holds 0 takes the comparison by parts from
/// the values that it reaches, not from each value of the type: a built one compares all the same.
#[test]
fn a_built_value_compares_beside_a_null_one() {
    let null = "let n: Option<i64> = 0; let e: Result<i64, i64> = 0;";
    let rows = [
        ("if n == 0 && e == 0 { return 3; } return 4;", 3),
        ("if find(3) == None { return 3; } return 4;", 4),
        ("if find(3) != None { return 3; } return 4;", 3),
        ("if find(0) == None { return 3; } return 4;", 3),
        ("if find(3) == Some(3) { return 3; } return 4;", 3),
        (
            "let p = find(3); if find(3) == p { return 3; } return 4;",
            3,
        ),
        (
            "let p = find(3); let q = find(0); if p == q { return 3; } return 4;",
            4,
        ),
        (
            "let p = if 1 == 1 { Some(2) } else { None }; if p == find(2) { return 3; } return 4;",
            3,
        ),
        ("if res(2) == Ok(2) { return 3; } return 4;", 3),
        ("if res(0) == Err(0) { return 3; } return 4;", 3),
        ("let p = res(2); if p != res(0) { return 3; } return 4;", 3),
    ];
    let (mut main, mut calls) = (DECLS.to_string(), String::new());
    for (at, (body, value)) in rows.iter().enumerate() {
        main += &format!("fn r{at}() -> i64 {{ {null} {body} }}\n");
        calls += &format!("if r{at}() != ({value}) {{ return {}; }}\n", at + 10);
    }
    main += &format!("fn score() -> i64 {{\n{calls}return 1;\n}}\n");
    assert_both("built_beside_null", &main, &[], 1);
}

/// What can hold the 0, and what the source does not show to be built, stays refused.
#[test]
fn a_value_that_the_null_can_reach_has_no_comparison_by_parts() {
    let null = "let n: Option<i64> = 0;";
    for (stem, body) in [
        ("null_name", "if n == None { return 3; }"),
        ("null_copy", "let m = n; if m == find(1) { return 3; }"),
        (
            "null_later",
            "let mut m = Some(1); m = n; if find(1) == m { return 3; }",
        ),
    ] {
        refused(
            stem,
            &format!("{null} {body} return 4;"),
            "E2005",
            Some("=="),
        );
    }
    let decls = [
        "fn pick(p: Option<i64>) -> i64 { if p == Some(1) { return 3; } return 4; }",
        "struct H { o: Option<i64> } fn pick(h: H) -> i64 { if h.o == None { return 3; } return 4; }",
        "fn give(p: Option<i64>) -> Option<i64> { return p; } fn pick() -> i64 { if give(Some(1)) == None { return 3; } return 4; }",
    ];
    for (at, decl) in decls.iter().enumerate() {
        let main = format!("{DECLS}{decl}\nfn score() -> i64 {{ {null} return 1; }}");
        let (status, log) = check(&format!("null_flow_{at}"), &main, &[]);
        assert_eq!(status, 1, "{decl}: {log}");
        assert!(log.contains("E2005"), "{decl}: {log}");
    }
}

/// A place may hold the record of another type, so a value is built only as the record that the
/// declared type names.
#[test]
fn a_record_of_another_type_has_no_comparison_by_parts() {
    for (stem, body) in [
        (
            "err_as_option",
            "let o: Option<i64> = Err(5); if o == None { return 3; }",
        ),
        (
            "some_as_result",
            "let r: Result<i64, i64> = Some(2); if r == Ok(2) { return 3; }",
        ),
        (
            "tuple_as_option",
            "let o: Option<i64> = (0, 2); if o == Some(2) { return 3; }",
        ),
        (
            "shorter_tuple",
            "let t: (i64, i64, i64) = (1, 2); if t == (1, 2, 3) { return 3; }",
        ),
    ] {
        refused(stem, &format!("{body} return 4;"), "E2005", Some("=="));
    }
    for (stem, decls) in [
        (
            "err_of_a_function",
            "fn load() -> Option<i64> { return Err(5); }\n\
             fn pick() -> i64 { let o = load(); if o == None { return 3; } return 4; }",
        ),
        (
            "tuple_in_a_part",
            "fn pick() -> i64 { let n: Option<i64> = 0; let o: Option<i64> = Some((1, 2)); \
             if o == Some(1) { return 3; } return 4; }",
        ),
    ] {
        let main = format!("{DECLS}{decls}\nfn score() -> i64 {{ return pick(); }}");
        let (status, log) = check(stem, &main, &[]);
        assert_eq!(status, 1, "{stem}: {log}");
    }
}

/// An inner function has its own parameters and locals, also under the names of the outer ones.
#[test]
fn an_inner_function_is_judged_with_its_own_names() {
    for (stem, decls) in [
        (
            "inner_param",
            "fn pick() -> i64 { fn t(o: Option<i64>) -> i64 { if o == None { return 4; } return 3; } \
             let o = Some(1); return t(0); }",
        ),
        (
            "inner_hides",
            "fn make() -> Option<i64> { return Some(1); }\n\
             fn pick() -> i64 { fn make() -> Option<i64> { return 0; } \
             if make() == None { return 4; } return 3; }",
        ),
    ] {
        let main = format!("{DECLS}{decls}\nfn score() -> i64 {{ return pick(); }}");
        let (status, log) = check(stem, &main, &[]);
        assert_eq!(status, 1, "{stem}: {log}");
    }
    let main = "fn outer() -> i64 { fn t(o: Option<i64>) -> i64 { if o == None { return 4; } \
        return 3; } return t(Some(1)); }\nfn score() -> i64 { return outer(); }";
    assert_eq!(check("inner_given_a_record", main, &[]).0, 0);
    let main = "fn outer() -> i64 { let n: Option<i64> = 0; \
        fn t() -> i64 { let p = Some(1); if p == None { return 4; } return 3; } return t(); }\n\
        fn score() -> i64 { return outer(); }";
    assert_build("inner_own_local", main, &[], 3);
    // `mindc test` stops at this comparison by name: it gives no other value.
    let (ok, log) = eval_passes("inner_own_local", main, &[], 3);
    assert!(!ok && log.contains("unsupported operation"), "{log}");
}

/// A condition that the source shows to be built is refused, also beside a null of its type.
#[test]
fn a_built_value_is_no_condition_beside_a_null() {
    let null = "let n: Option<i64> = 0; if n { return 4; }";
    for (stem, body) in [
        ("built_call", "if find(0) { return 3; }"),
        ("built_name", "let p = Some(1); if p { return 3; }"),
        (
            "built_guard",
            "match 1 { k if find(0) => { return 3; }, _ => { return 4; } }",
        ),
    ] {
        refused(stem, &format!("{null} {body} return 4;"), "E2001", None);
    }
    let main = "fn f(p: Option<i64>) -> i64 { if p { return 4; } return 3; }\n\
        fn score() -> i64 { let n: Option<i64> = 0; return f(n); }";
    assert_both("null_parameter_condition", main, &[], 3);
}
