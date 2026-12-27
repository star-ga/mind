// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A block with no value where a value is needed is refused (E2001), with its position.
//!
//! A block has the value of its final expression. A block that ends in a statement has no
//! value; the compiler used to give the last value that lowering held (`let a: i64 =
//! { if z > 1 { z = 5; } };` made `a` 5) or 0. The tables cross each END of a block with a
//! `let`, and each PLACE that needs a value with one END. Every refused row has a twin that
//! runs: the same place with a value, or an end that gives one.
//!
//! In a refused row `~` marks the position that the message must name.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "block_unit_value/last_semicolon.rs"]
mod last_semicolon;
#[path = "block_unit_value/names_and_types.rs"]
mod names_and_types;
#[path = "block_unit_value/never_ends.rs"]
mod never_ends;
#[path = "block_unit_value/unit_places.rs"]
mod unit_places;

use common::legs;

const TARGET: &str = "block_unit_value";
const ITEMS: &str = "struct P { x: i64, y: i64 }\n\
    fn inc(v: i64) -> i64 { return v + 1; }\n\
    fn unit() { print(1); }\n\
    fn outer() -> () { unit() }\n\
    fn inferred(v: i64) { return v + 2; }\n";
const LOCALS: &str = "    let mut z: i64 = 3;\n    let one: i64 = 1;\n    \
    let mut xs: [i64; 2] = [1, 2];\n    let ys: [i64; 7] = [10, 11, 12, 13, 14, 15, 16];\n    \
    let mut p = P { x: 1, y: 2 };\n";

/// The ends that give no value.
const NO_VALUE: &[(&str, &str)] = &[
    ("let", "let q: i64 = 5;"),
    ("assign", "z = 5;"),
    ("compound", "z += 5;"),
    ("index_store", "xs[0] = 5;"),
    ("field_store", "p.x = 5;"),
    ("if", "if z > 1 { z = 5; }"),
    ("if_value", "if z > 1 { 5 }"),
    ("if_else", "if z > 1 { z = 5; } else { z = 6; }"),
    ("if_then_only", "if z > 1 { 5 } else { z = 6; }"),
    ("if_else_only", "if z > 1 { z = 5; } else { 6 }"),
    ("else_if", "if z > 9 { 1 } else if z > 1 { 5 }"),
    ("match", "match z { 3 => { z = 5; } _ => { z = 6; } }"),
    ("match_bare", "match z { 3 => z = 5, _ => z = 6 }"),
    ("match_one", "match z { 3 => { z = 5; } _ => 6 }"),
    ("match_empty", "match z { 3 => {} _ => {} }"),
    ("while", "while z < 5 { z = z + 1; }"),
    ("loop_break", "loop { if z > 5 { break; } z = z + 1; }"),
    ("while_false", "while 1 == 2 { return 9; }"),
    ("for", "for i in 0..2 { z = z + i; }"),
    ("unit_call", "unit();"),
    ("unit_call_of_a_call", "outer()"),
    ("print", "print(1);"),
    ("assert", "assert z == 3;"),
    ("region", "region { z = 5; }"),
    ("nested", "{ z = 5; }"),
    ("nested_if", "{ if z > 1 { z = 5; } }"),
    // An expression with `;` is a statement.
    ("value_semicolon", "5;"),
    ("call_semicolon", "inc(4);"),
    ("call_semicolon_note", "z = 4; inc(z)\n    ; // a word\n   "),
    ("match_semicolon", "match z { 3 => 5, _ => 6 };"),
    ("then_semicolon", "if z > 1 { inc(4); } else { 6 }"),
    ("else_semicolon", "if z > 1 { 5 } else { inc(4); }"),
    ("arm_semicolon", "match z { 3 => { inc(4); } _ => 6 }"),
    ("region_semicolon", "region { inc(4); }"),
    ("nested_semicolon", "{ inc(4); }"),
    ("semicolon_after_a_nest", "{ { inc(8); } 5 };"),
];

/// The ends that give a value or do not come to the end, and what `run` returns.
const VALUE: &[(&str, &str, i64)] = &[
    ("tail", "z = 5; z", 5),
    ("if_else", "if z > 1 { 5 } else { 6 }", 5),
    (
        "else_if",
        "if z > 9 { 1 } else if z > 1 { 5 } else { 6 }",
        5,
    ),
    ("if_return", "if z > 1 { 5 } else { return 9; }", 5),
    ("match", "match z { 3 => 5, _ => 6 }", 5),
    (
        "match_return",
        "match z { 4 => { return 9; } _ => { let q: i64 = 4; q + 1 } }",
        5,
    ),
    ("nested", "{ 5 }", 5),
    ("inferred_call", "inferred(3)", 5),
    ("after_a_loop", "while z < 5 { z = z + 1; } z", 5),
    ("call", "inc(4)", 5),
    ("note_with_a_semicolon", "inc(4) // a word;\n   ", 5),
    (
        "inner_semicolons",
        "inc(8); { inc(7); } if z > 1 { inc(6); } inc(4)",
        5,
    ),
    ("unread_let", "let u = { inc(8); }; inc(4)", 5),
    ("return", "return 7;", 7),
    (
        "both_return",
        "if z > 1 { return 7; } else { return 8; }",
        7,
    ),
    ("return_then_more", "return 7; z = 5;", 7),
    ("return_in_a_nest", "{ return 7; };", 7),
    ("endless", "loop { z = z + 1; if z > 6 { return z; } }", 7),
    (
        "endless_by_a_comparison",
        "while 1 == 1 { z = z + 1; if z > 6 { return z; } }",
        7,
    ),
    (
        "endless_with_an_inner_break",
        "loop { while true { break; } z = z + 1; if z > 6 { return z; } }",
        7,
    ),
];

/// The places that need a value: `@` is the block, and 5 in it gives this result.
const PLACES: &[(&str, &str, i64)] = &[
    ("let_no_type", "let a = ~@;\n    return a;", 5),
    (
        "let_mut",
        "let mut a: i64 = ~@;\n    a = a + 1;\n    return a;",
        6,
    ),
    (
        "assign",
        "let mut a: i64 = 1;\n    a = ~@;\n    return a;",
        5,
    ),
    (
        "compound",
        "let mut a: i64 = 1;\n    a += ~@;\n    return a;",
        6,
    ),
    ("inner_let", "return { let b: i64 = ~@; b };", 5),
    ("return", "return ~@;", 5),
    ("argument", "return inc(~@);", 6),
    ("field", "let q = P { x: ~@, y: 1 };\n    return q.x;", 5),
    ("element", "let q: [i64; 2] = [1, ~@];\n    return q[1];", 5),
    ("tuple", "let (m, n) = (1, ~@);\n    return m + n;", 6),
    ("operand", "return 1 + ~@;", 6),
    ("negated", "return 20 + (-~@);", 15),
    ("index", "return ys[~@];", 15),
    ("condition", "if ~@ > 4 { return 2; }\n    return 1;", 2),
    ("whole_condition", "if ~@ { return 2; }\n    return 1;", 2),
    (
        "while_condition",
        "let mut k: i64 = 0;\n    while k < ~@ { k = k + 1; }\n    return k;",
        5,
    ),
    ("scrutinee", "return match ~@ { 5 => 2, _ => 1 };", 2),
    (
        "arm",
        "let a: i64 = ~match one { 1 => @, _ => 1 };\n    return a;",
        5,
    ),
    (
        "then",
        "let a: i64 = ~if one == 1 @ else { 1 };\n    return a;",
        5,
    ),
    ("else", "return inc(~if one != 1 { 1 } else @);", 6),
    ("parentheses", "let a: i64 = ~(@);\n    return a;", 5),
    ("cast", "let a: i64 = ~@ as i64;\n    return a;", 5),
    ("field_store", "p.y = ~@;\n    return p.y;", 5),
    ("index_store", "xs[1] = ~@;\n    return xs[1];", 5),
    ("print", "print(~@);\n    return 4;", 4),
    (
        "in_a_loop",
        "let mut t: i64 = 0;\n    for i in 0..1 { let a: i64 = ~@; t = t + a; }\n    return t;",
        5,
    ),
];

fn program(body: &str) -> String {
    format!("{ITEMS}fn run() -> i64 {{\n{LOCALS}    {body}\n}}\n")
}

/// Is the program refused with E2001 at the `~`, and with no other error?
/// A `^` marks a second error: the operator beside a value of unit is refused too (`E2005`).
fn refused(stem: &str, marked: &str) -> Result<(), String> {
    let place = |mark: char| {
        let other = if mark == '~' { '^' } else { '~' };
        let text = marked.replace(other, "");
        text.find(mark).map(|at| {
            let line = text[..at].matches('\n').count() + 1;
            let column = at - text[..at].rfind('\n').map_or(0, |n| n + 1) + 1;
            format!(":{line}:{column}: error")
        })
    };
    let first = place('~').expect("a mark");
    let mut wanted = vec![(first, "E2001")];
    wanted.extend(place('^').map(|at| (at, "E2005")));
    let (rc, out) = legs::check(TARGET, stem, &marked.replace(['~', '^'], ""));
    let errors: Vec<&str> = out.lines().filter(|l| l.contains(": error")).collect();
    let found =
        |(at, code): &(String, &str)| errors.iter().any(|l| l.contains(at) && l.contains(code));
    if rc == 1 && errors.len() == wanted.len() && wanted.iter().all(found) {
        return Ok(());
    }
    Err(format!("{stem}: want {wanted:?}, status {rc}:\n{out}"))
}

/// Does `run` give `want` in `mindc test`, and does `mindc check` take the program?
fn runs(stem: &str, run: &str, want: i64) -> Result<(), String> {
    let test = format!(
        "{run}\n#[test]\nfn t() {{\n    let r: i64 = run();\n    assert r == {want};\n}}\n"
    );
    let check = legs::check(TARGET, stem, run);
    let eval = legs::eval_test(TARGET, stem, &test);
    for ((rc, out), needle) in [(check, ""), (eval, "1 passed; 0 failed")] {
        if rc != 0 || !out.contains(needle) {
            return Err(format!("{stem}: status {rc}, want {want}:\n{out}"));
        }
    }
    Ok(())
}

/// The MLIR executable of all rows together: `main` counts the rows with the right value.
fn all_run(stem: &str, items: &str, locals: &str, rows: &[(String, i64)]) {
    let mut src = items.to_string();
    let mut main = String::from("fn main() -> i64 {\n    let mut right: i64 = 0;\n");
    for (i, (body, want)) in rows.iter().enumerate() {
        src += &format!("fn run{i}() -> i64 {{\n{locals}    {body}\n}}\n");
        main += &format!("    if run{i}() == {want} {{ right = right + 1; }}\n");
    }
    src += &format!("{main}    return right;\n}}\n");
    if let Some(code) = legs::mlir_exit(TARGET, stem, &src) {
        assert_eq!(
            code as usize,
            rows.len(),
            "{stem}: rows with the right value"
        );
    }
}

fn all_ok(rows: Vec<Result<(), String>>) {
    assert!(!rows.is_empty(), "no row ran");
    let count = rows.len();
    let bad: Vec<String> = rows.into_iter().filter_map(Result::err).collect();
    assert!(
        bad.is_empty(),
        "{} of {count} rows:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

#[test]
fn each_end_with_no_value_is_refused() {
    let row = |(name, end): &(&str, &str)| {
        let body = format!("let a: i64 = ~{{ {end} }};\n    return a;");
        refused(&format!("end_{name}"), &program(&body))
    };
    all_ok(NO_VALUE.iter().map(row).collect());
}

#[test]
fn each_place_refuses_a_block_with_no_value() {
    let row = |(name, place, _): &(&str, &str, i64)| {
        let body = place.replace('@', "{ if z > 1 { z = 5; } }");
        refused(&format!("place_{name}"), &program(&body))
    };
    all_ok(PLACES.iter().map(row).collect());
}

/// A plain call of a function with no result is a value of type unit. A body with a result type gives
/// a value at each end, by its text alone.
#[test]
fn unit_values_stay_valid_and_an_open_end_is_refused() {
    let unit = "fn give(v: i64) -> () { print(v); }\nfn none() { }\n\
        fn only(u: ()) -> i64 { return 4; }\n\
        fn run() -> i64 { let u: () = give(1); let w = none(); return only(u) + only(none()) - 4; }\n";
    let sign = "fn sign(v: i64) -> i64 { if v > 0 { return 1; } if v <= 0 { return 3; } ~}\n\
        fn run() -> i64 { return sign(5) + sign(0 - 5); }\n";
    let part = "fn part(v: i64) -> i64 { if v > 1 { 5 } ~}\n\
        fn run() -> i64 { let a: i64 = { part(9) }; return a; }\n";
    let early = "fn early(v: i64) { if v > 1 { return; } print(v); return; }\n\
        fn run() -> i64 { let a: i64 = ~{ early(1); }; return a; }\n";
    let constant = "const C: i64 = ~{ print(1); };\nfn run() -> i64 { return C; }\n";
    all_ok(vec![
        runs("unit_values", unit, 4),
        refused("no_run_takes_the_end", sign),
        refused("end_of_a_function_with_a_result", part),
        refused("early_return_call", early),
        refused("const", constant),
    ]);
}

#[test]
fn each_end_with_a_value_runs() {
    let body = |end: &str| format!("let a: i64 = {{ {end} }};\n    return a;");
    let row = |(name, end, want): &(&str, &str, i64)| {
        runs(&format!("value_{name}"), &program(&body(end)), *want)
    };
    all_ok(VALUE.iter().map(row).collect());
    let rows: Vec<(String, i64)> = VALUE
        .iter()
        .map(|(_, end, want)| (body(end), *want))
        .collect();
    all_run("values", ITEMS, LOCALS, &rows);
}

#[test]
fn each_place_takes_a_block_with_a_value() {
    let body = |place: &str| {
        place
            .replace('~', "")
            .replace('@', "{ if z > 1 { 5 } else { 6 } }")
    };
    let row = |(name, place, want): &(&str, &str, i64)| {
        runs(&format!("place_ok_{name}"), &program(&body(place)), *want)
    };
    all_ok(PLACES.iter().map(row).collect());
    let rows: Vec<(String, i64)> = PLACES
        .iter()
        .map(|(_, place, want)| (body(place), *want))
        .collect();
    all_run("places", ITEMS, LOCALS, &rows);
}

#[test]
fn a_block_with_no_value_stays_valid_where_none_is_needed() {
    let body = |end: &str| {
        format!(
            "{{ {end} }}\n    match one {{ 1 => {{ {end} }} _ => {{}} }}\n    let u = {{ {end} }};\n    return 4;"
        )
    };
    let row = |(name, end): &(&str, &str)| runs(&format!("stmt_{name}"), &program(&body(end)), 4);
    all_ok(NO_VALUE.iter().map(row).collect());
    // A function with no result, one that writes it as `()`, and a name bound again.
    let bodies = "fn a(v: i64) { if v > 1 { print(v); } }\nfn b(v: i64) -> () { a(v); }\n\
        fn c() { return a(2); }\nfn run() -> i64 { a(1); b(1); c(); return 4; }\n";
    let again = program("let u = { print(1); };\n    let u = 4;\n    return u;");
    all_ok(vec![
        runs("unit_functions", bodies, 4),
        runs("bound_again", &again, 4),
    ]);
    all_run(
        "statements",
        ITEMS,
        LOCALS,
        &NO_VALUE
            .iter()
            // The build refuses a store in a fixed array in a branch (E6009).
            .filter(|(name, _)| *name != "index_store")
            .map(|(_, end)| (body(end), 4))
            .collect::<Vec<_>>(),
    );
}

/// `mindc test` and the native back end run no whole type check: they refuse the form too.
#[test]
fn the_routes_with_no_type_check_refuse_it() {
    let end = "if one == 1 { z = 5; } else { z = 6; }";
    let run = program(&format!("let a: i64 = {end};\n    return a;"));
    let test = format!("{run}\n#[test]\nfn t() {{ assert run() == 5; }}\n");
    let (rc, out) = legs::eval_test(TARGET, "route_test", &test);
    assert_eq!(rc, 1, "{out}");
    assert!(out.contains("this has no value"), "{out}");
    let main = format!("{run}fn main() -> i64 {{ return run(); }}\n");
    match legs::native(TARGET, "route_native", &main) {
        legs::Native::Failed(why) => assert!(why.contains("this has no value"), "{why}"),
        other => panic!("the native route: {other:?}"),
    }
    let right = run.replace("z = 5;", "5").replace("z = 6;", "6");
    let main = format!("{right}fn main() -> i64 {{ return run(); }}\n");
    println!(
        "NATIVE with a value: {:?}",
        legs::native(TARGET, "route_native_ok", &main)
    );
}
