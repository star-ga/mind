// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A tuple has no more names than elements where it is taken apart (`E2620`), for each value whose
//! type a declaration gives: one name too many read memory behind the tuple. Fewer names read their
//! own elements in a build. `aggshape_reject` has the tuple literal.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test tuple_names_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    assert_both, assert_build, assert_refused, assert_wrong_program, check,
};

const DECLS: &str = "import pairs;
struct S { p: (i64, i64) }
fn two() -> (i64, i64) { return (11, 22); }
fn three() -> (i64, i64, i64) { return (1, 2, 3); }
";
const PAIRS: &str = "pub fn pair() -> (i64, i64) { return (11, 22); }\n";

fn program(function: &str, body: &str) -> String {
    format!("{DECLS}{function}\nfn score() -> i64 {{ {body} }}")
}

/// Name, a function beside `score`, the body of `score`.
const WRONG: &[(&str, &str, &str)] = &[
    (
        "name",
        "",
        "let t = two(); let (a, b, c) = t; return a + b + c;",
    ),
    ("call", "", "let (a, b, c) = two(); return a + b + c;"),
    (
        "parameter",
        "fn f(t: (i64, i64)) -> i64 { let (a, b, c) = t; return a + b + c; }",
        "return f((1, 2));",
    ),
    (
        "field",
        "",
        "let s = S { p: (1, 2) }; let (a, b, c) = s.p; return a + b + c;",
    ),
    (
        "imported",
        "",
        "let (a, b, c) = pairs.pair(); return a + b + c;",
    ),
    (
        "written_type",
        "",
        "let t: (i64, i64) = two(); let (a, b, c) = t; return a + b + c;",
    ),
    (
        "in_a_branch",
        "",
        "let t = two(); if t.0 > 1 { let (a, b, c) = t; return a + b + c; } return 0;",
    ),
    (
        "payload",
        "",
        "let r: Result<(i64, i64), i64> = Ok((1, 2)); \
         return match r { Ok((a, b, c)) => a + b + c, Err(e) => e, };",
    ),
    ("literal", "", "let (a, b, c) = (1, 2); return a + b + c;"),
];

const RIGHT: &[(&str, &str, &str, i64)] = &[
    (
        "name",
        "",
        "let t = two(); let (a, b) = t; return a + b;",
        33,
    ),
    ("call", "", "let (a, b, c) = three(); return a + b + c;", 6),
    (
        "imported",
        "",
        "let (a, b) = pairs.pair(); return a + b;",
        33,
    ),
    (
        "field",
        "",
        "let s = S { p: (1, 2) }; let (a, b) = s.p; return a * 10 + b;",
        12,
    ),
    (
        "parameter",
        "fn f(t: (i64, i64)) -> i64 { let (a, b) = t; return a * 10 + b; }",
        "return f((1, 2));",
        12,
    ),
    // The second `t` is another variable.
    (
        "second_let",
        "",
        "let t = two(); let t = three(); let (a, b, c) = t; return a + b + c;",
        6,
    ),
];

#[test]
fn a_tuple_with_more_names_than_elements_is_refused() {
    for (name, function, body) in WRONG {
        let stem = format!("tuple_names_{name}");
        let main = program(function, body);
        assert_wrong_program(&stem, &main, &[("pairs", PAIRS)], "E2620");
        let (_, log) = check(&stem, &main, &[("pairs", PAIRS)]);
        let reports = log.matches("tuple destructuring binds").count();
        assert_eq!(reports, 1, "{name}: one report for one place\n{log}");
    }
}

#[test]
fn a_tuple_with_a_name_for_each_element_keeps_its_value() {
    for (name, function, body, want) in RIGHT {
        let stem = format!("tuple_names_right_{name}");
        assert_both(&stem, &program(function, body), &[("pairs", PAIRS)], *want);
    }
}

#[test]
fn fewer_names_than_elements_read_their_own_elements() {
    for (name, body) in [
        ("call", "let (a, b) = three(); return a * 10 + b;"),
        (
            "name",
            "let t = three(); let (a, b) = t; return a * 10 + b;",
        ),
    ] {
        let stem = format!("tuple_names_fewer_{name}");
        assert_build(&stem, &program("", body), &[("pairs", PAIRS)], 12);
    }
}

/// The declaration of `id` says nothing of the number of elements.
#[test]
fn a_value_of_an_unknown_type_is_accepted_as_before() {
    let function = "fn id<T>(x: T) -> T { return x; }\n\
                    fn any<T>(x: T) -> i64 { let (a, b, c) = x; return 0; }";
    let (_, log) = check(
        "tuple_names_open",
        &program(function, "let (a, b) = id(two()); return a + b;"),
        &[("pairs", PAIRS)],
    );
    assert!(!log.contains("E2620"), "{log}");
}

/// `vec_get` gives a tuple as an integer: the type of the list says what the element is.
// Mutants: `count_names_of` asks no `is_read_back`; it counts nothing for a value read back.
#[test]
fn an_element_is_taken_apart_by_the_type_of_its_list() {
    let decls = "import std.vec;\nstruct R { x: i64, y: i64 }\n";
    let main = |of: &str, items: &str, read: &str| {
        let list = format!("let l: array<{of}> = [{items}];");
        format!("{decls}fn score() -> i64 {{ {list} {read} }}")
    };
    let pair = "let (a, b) = vec_get(l, 0); return a";
    for (stem, of, items, read) in [
        ("pair", "(i64, i64)", "(2, 4)", format!("{pair} * b;")),
        (
            "narrow",
            "(u8, i64)",
            "(2, 4)",
            format!("{pair} as i64 * b;"),
        ),
        (
            "name",
            "(i64, i64)",
            "(2, 4)",
            "let t = vec_get(l, 0); let (a, b) = t; return a * b;".into(),
        ),
        (
            "fewer",
            "(i64, i64, i64)",
            "(2, 4, 5)",
            format!("{pair} * b;"),
        ),
    ] {
        assert_build(&format!("apart_{stem}"), &main(of, items, &read), &[], 8);
    }
    for (stem, of, items, code) in [
        ("more", "(i64, i64)", "(2, 4)", "E2620"),
        ("number", "i64", "2, 4", "E2001"),
        ("record", "R", "R { x: 2, y: 4 }", "E2001"),
        ("list", "array<i64>", "[2, 4]", "E2001"),
    ] {
        let read = "let (a, b, c) = vec_get(l, 0); return a;";
        assert_refused(
            &format!("apart_{stem}"),
            &main(of, items, read),
            &[],
            &[code],
        );
    }
}
