// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A list literal with a computed element and no written type, `let mut a = [f(1), f(2)];`, and a
//! second name of it. The build has one list under both names and `mindc test` has two, so where
//! one name changes the list and the other one is read behind that, the build asks for the type.
#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused, eval_passes};

const ID: &str = "fn id(x: i64) -> i64 { return x; }\n";
const NESTED: &str = "let mut g = [[id(1), id(2)], [id(3), id(4)]];";

fn program(decls: &str, body: &str) -> String {
    format!("{ID}{decls}fn score() -> i64 {{ {body} }}\n")
}

// Mutant: `find` gives `None`.
#[test]
fn a_change_that_two_names_would_share_is_refused() {
    let own = "struct P { xs: array<i64> }\n";
    for (stem, decls, body) in [
        ("store", "", "let b = a; a[0] = 9; return b[0];"),
        ("other_way", "", "let mut b = a; b[0] = 9; return a[0];"),
        ("plus", "", "let b = a; a[0] += 5; return b[0];"),
        ("push", "", "let b = a; a.push(3); return b.len();"),
        ("third", "", "let b = a; let c = b; a[0] = 9; return c[0];"),
        ("set", "", "let b = a; a.set(0, 9); return b[0];"),
        ("pop", "", "let b = a; let x = a.pop(); return b.len();"),
        (
            "match",
            "",
            "let b = match id(1) { 1 => a, _ => a }; a[0] = 9; return b[0];",
        ),
        (
            "tuple",
            "",
            "let (b, n) = (a, 5); a[0] = 9; return b[0] + n;",
        ),
        ("typed", "", "let b: array<i64> = a; a[0] = 9; return b[0];"),
        (
            "field",
            own,
            "let p = P { xs: a }; a[0] = 9; return p.xs[0];",
        ),
        (
            "variant",
            "enum E { V(array<i64>), N }\n",
            "let e = E.V(a); a[0] = 9; return match e { E.V(v) => v[0], E.N => 0 };",
        ),
        (
            "gone",
            "",
            "let b = a; if a[0] == 1 { let b = [id(7), id(8)]; } a[0] = 9; return b[0];",
        ),
        (
            "element",
            "",
            "let mut g: array<array<i64>> = []; g.push(a); a[0] = 9; return g[0][0];",
        ),
        (
            "round",
            "",
            "let mut s = 0; for i in 0..2 { let mut b = a; s += b[0]; b[0] = 9; } return s;",
        ),
    ] {
        let main = program(decls, &format!("let mut a = [id(1), id(2)]; {body}"));
        let words = ["E6009", "gets a second name", "let mut a: [i64; 2]"];
        assert_refused(&format!("second_{stem}"), &main, &[], &words);
    }
}

#[test]
fn a_row_of_an_untyped_list_is_such_a_name_too() {
    for (stem, body) in [
        ("name", "let mut r = g[0]; r[0] = 9; return g[0][0];"),
        ("all", "let h = g; g[0][0] = 9; return h[0][0];"),
        (
            "for",
            "for r in g { let mut q = r; q[0] = 9; } return g[0][0];",
        ),
        ("for_itself", "for r in g { r[0] = 9; } return g[0][0];"),
    ] {
        let main = program("", &format!("{NESTED} {body}"));
        assert_refused(&format!("row_{stem}"), &main, &[], &["gets a second name"]);
    }
}

/// One row at two places of a table: a store into the one is read in the other.
// Mutant: a read of the name that was changed does not count.
#[test]
fn a_row_that_a_table_has_two_times_is_refused() {
    let row = "let row = [id(1), id(2)];";
    for (stem, table) in [
        ("literal", "let mut g: array<array<i64>> = [row, row];"),
        (
            "loop",
            "let mut g: array<array<i64>> = []; for i in 0..2 { g.push(row); }",
        ),
    ] {
        let main = program("", &format!("{row} {table} g[0][0] = 9; return g[1][0];"));
        assert_refused(
            &format!("twice_{stem}"),
            &main,
            &[],
            &["gets a second name"],
        );
    }
    let other = format!(
        "{row} let two = [id(3), id(4)]; let mut g: array<array<i64>> = [row, two]; \
         g[0][0] = 9; return g[0][0] * 10 + g[1][0];"
    );
    assert_build("two_rows", &program("", &other), &[], 93);
}

/// An imported module and a method are looked at as the program is.
#[test]
fn the_body_of_a_module_and_of_a_method_is_looked_at() {
    let body = "{ let mut a = [id(1), id(2)]; let b = a; a[0] = 9; return b[0]; }";
    let util = format!("{ID}pub fn first() -> i64 {body}\n");
    let main = "import util;\nfn score() -> i64 { return util.first(); }\n";
    assert_refused("module", main, &[("util", &util)], &["gets a second name"]);
    let method = format!(
        "struct P {{ n: i64 }}\ntrait First {{ fn first(self) -> i64 }}\n\
         impl First for P {{ fn first(self) -> i64 {body} }}\n"
    );
    let main = program(&method, "let p = P { n: 1 }; return p.first();");
    assert_refused("method", &main, &[], &["gets a second name"]);
}

// Mutants: a change counts before the second name; a read counts behind a new `let`; the depth of
// a change is not compared.
#[test]
fn a_program_where_no_change_is_shared_builds() {
    let two = "let mut a = [id(1), id(2)];";
    for (stem, body, value) in [
        (
            "no_change",
            format!("{two} let b = a; return a[0] * 10 + b[1];"),
            12,
        ),
        (
            "before",
            format!("{two} a[0] = 9; let b = a; return a[0] * 10 + b[0];"),
            99,
        ),
        (
            "new_name",
            format!("{two} let mut b = a; b[0] = 9; return b[0] * 10 + b[1];"),
            92,
        ),
        (
            "same_line",
            format!("{two} let b = a; a[0] = b[0] + 1; return a[0];"),
            2,
        ),
        (
            "elements",
            format!("{two} let t = a[0]; a[0] = a[1]; a[1] = t; return a[0];"),
            2,
        ),
        (
            "rows",
            format!("{NESTED} let t = g[0]; g[0] = g[1]; g[1] = t; return g[0][0] * 10 + g[1][0];"),
            31,
        ),
    ] {
        assert_both(&format!("free_{stem}"), &program("", &body), &[], value);
    }
}

/// A row that each round takes again. (`mindc test` has no store into a row.)
#[test]
fn a_row_that_each_round_takes_again_builds() {
    let body = format!(
        "{NESTED} for i in 0..2 {{ let row = g[i]; let v = row[0] + 1; g[i][1] = v; }} \
         return g[0][1] * 10 + g[1][1];"
    );
    assert_build("row_of_a_round", &program("", &body), &[], 24);
}

/// The next row of a table: each round makes a new list, so no change reaches the one before.
#[test]
fn a_new_list_in_each_round_is_no_second_name() {
    let table = "let mut prev = [id(1), id(1), id(1)]; for i in 0..2 { \
                 let mut cur = [id(1), id(0), id(0)]; \
                 for j in 1..3 { cur[j] = cur[j - 1] + prev[j]; } prev = cur; } return prev[2];";
    assert_both("table", &program("", table), &[], 6);
    let rows = "let mut out: array<array<i64>> = []; for i in 0..2 { \
                let mut row = [id(i), id(i)]; row[0] = 7; out.push(row); } \
                return out[0][1] * 10 + out[1][1];";
    assert_both("rows_of_a_loop", &program("", rows), &[], 1);
}

/// The list is only given on, and its other name has a written type: 0.10.6 builds these.
// Mutant: an assignment gives a name with a written type a list without one.
#[test]
fn a_change_through_a_typed_name_builds_as_before() {
    let first = "fn first(v: array<i64>) -> i64 { return v[0]; }\n";
    let list = "let a = [id(1), id(2)];";
    for (stem, body) in [
        (
            "let",
            format!("{list} let mut b: array<i64> = a; b[0] = 5; return first(a);"),
        ),
        (
            "assigned",
            format!("{list} let mut b: array<i64> = []; b = a; b[0] = 5; return first(a);"),
        ),
    ] {
        assert_build(&format!("typed_{stem}"), &program(first, &body), &[], 5);
    }
    let param = format!(
        "{first}fn put(b: array<i64>) -> i64 {{ {list} b = a; b[0] = 5; return first(a); }}\n"
    );
    let body = "let z: array<i64> = [3]; return put(z);";
    assert_build("typed_param", &program(&param, body), &[], 5);
}

/// The record had its list from a name that is only given on: 0.10.6 builds it.
#[test]
fn a_change_through_a_typed_field_builds_as_before() {
    let decls = "struct S { xs: array<i64> }\nfn second(v: array<i64>) -> i64 { return v[1]; }\n";
    let body = "let a = [id(1), id(2)]; let mut s = S { xs: a }; s.xs[0] = 5; \
                return s.xs[0] * 10 + second(a);";
    assert_build("typed_field", &program(decls, body), &[], 52);
}

/// The two ways out that the message names, and the literal of constants, which is a copy.
#[test]
fn the_written_type_and_the_constants_say_which_one_it_is() {
    let body = "let b = a; a[0] = 9; return a[0] * 10 + b[0];";
    for (stem, list, value) in [
        ("copy", "let mut a: [i64; 2] = [id(1), id(2)];", 91),
        ("one", "let mut a: array<i64> = [id(1), id(2)];", 99),
        ("constants", "let mut a = [1, 2];", 91),
    ] {
        assert_both(
            &format!("typed_{stem}"),
            &program("", &format!("{list} {body}")),
            &[],
            value,
        );
    }
    // `mindc test` has the copy of 0.10.6 without the type, too.
    let main = program("", &format!("let mut a = [id(1), id(2)]; {body}"));
    let (passes, text) = eval_passes("untyped_test", &main, &[], 91);
    assert!(passes, "{text}");
}
