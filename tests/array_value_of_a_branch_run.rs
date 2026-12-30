// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An array of numbers as the value of an `if` or a `match`, and a loop over an array that its
//! body changes.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test array_value_of_a_branch_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused};

const IF: &str = "if k == 1 { [1, 2, 3] } else { [4, 5, 6] }";
const MATCH: &str = "match k { 1 => [1, 2, 3], _ => [4, 5, 6] }";
const NESTED: &str = "if k == 1 { if k > 5 { [7, 8, 9] } else { [1, 2, 3] } } else { [4, 5, 6] }";
const BLOCK: &str = "if k == 1 { let z = 1; [1, 2, 3] } else { [4, 5, 6] }";
const SUM: &str = "fn sum3(a: [i64; 3]) -> i64 { a[0] + a[1] + a[2] }\n";

/// Two literals of one length were built as lists that nothing read as lists.
#[test]
fn two_literals_of_one_length_give_an_array() {
    for (name, value) in [("if", IF), ("match", MATCH), ("nested", NESTED)] {
        let uses = [
            ("index", "v[1]", 2),
            ("dynamic", "v[k]", 2),
            ("sum", "sum3(v)", 6),
            ("copy", "{ let w = v; w[0] + w[2] }", 4),
        ];
        for (read, tail, wanted) in uses {
            let main = format!("{SUM}fn score() -> i64 {{ let k = 1; let v = {value}; {tail} }}\n");
            assert_both(&format!("array_of_{name}_{read}"), &main, &[], wanted);
        }
    }
}

/// The value of a block, of an operator on two literals and of a branch beside a name is an array
/// too, in each place of a fixed array: the build took the name of one for a list and stopped. The
/// rows of `lists` hold a list on one way, which is a list on the other one then: the program ended
/// with a memory fault.
// Mutants: `literal_length` knows no operator; it knows the ends of no branch; `names` reads the
// name of a block by the outer name; `heap_list` leaves the name of a literal as it is.
#[test]
fn a_value_of_literals_is_an_array_in_each_place() {
    let arrays = [
        "{ [1, 2, 3] }",
        "{ let p = [1, 2, 3]; p }",
        "[0, 1, 2] + [1, 1, 1]",
        "[2, 3, 4] - o",
        "p * o",
        "(p & [7, 7, 7]) | z",
        "p + z + z",
        "if k == 1 { p } else { [4, 5, 6] }",
        "if k == 1 { let q = [1, 2, 3]; q } else { p }",
        "if k == 1 { p + z } else { o }",
        "if k == 1 { ABC } else { [4, 5, 6] }",
        "b",
    ];
    let lists = [
        "if k == 1 { let p: array<i64> = [1, 2, 3]; p } else { [4, 5, 6] }",
        "if k == 1 { p } else { xs }",
        "if k == 1 { xs } else { p }",
        "if k == 1 { p } else { [4, 5] }",
    ];
    let of_array = [
        "sum3({v})",
        "let v = {v}; sum3(v)",
        "let v = {v}; let w: [i64; 3] = v; sum3(w)",
        "let v: [i64; 3] = {v}; sum3(v)",
        "let mut v = {v}; v[1] = 2; sum3(v)",
        "let mut v: [i64; 3] = [0, 0, 0]; v = {v}; sum3(v)",
        "let r = R { a: {v} }; sum3(r.a)",
    ];
    let of_list = [
        "sum3({v})",
        "let v = {v}; sum3(v)",
        "let v = {v}; let w: [i64; 3] = v; sum3(w)",
        "let v = {v}; total(v)",
        "let v: array<i64> = {v}; total(v)",
        "let v = {v}; let mut t = 0; for x in v { t = t + x; } t",
    ];
    for (stem, values, places) in [
        ("value_array", &arrays[..], &of_array[..]),
        ("value_list", &lists[..], &of_list[..]),
    ] {
        let mut main = format!(
            "const ABC: [i64; 3] = [1, 2, 3];\nstruct R {{ a: [i64; 3] }}\n{SUM}\
             fn total(a: array<i64>) -> i64 {{ let mut t = 0; for x in a {{ t = t + x; }} t }}\n"
        );
        let mut calls = String::new();
        for (at, value) in values.iter().enumerate() {
            for (to, place) in places.iter().enumerate() {
                let body = place.replace("{v}", value);
                main += &format!(
                    "fn r{at}_{to}(k: i64) -> i64 {{ let p = [1, 2, 3]; let o = [1, 1, 1]; \
                     let z = [0, 0, 0]; let xs: array<i64> = [1, 2, 3]; \
                     let b = if k == 1 {{ [1, 2, 3] }} else {{ [4, 5, 6] }}; {body} }}\n"
                );
                calls += &format!("if r{at}_{to}(1) != 6 {{ return {}; }}\n", at * 10 + to + 1);
            }
        }
        main += &format!("fn score() -> i64 {{\n{calls}return 0;\n}}\n");
        // `mindc test` has no operator on arrays.
        assert_build(stem, &main, &[], 0);
    }
}

#[test]
fn it_is_an_argument_a_result_and_a_store() {
    let argument = format!("{SUM}fn score() -> i64 {{ let k = 2; sum3({IF}) }}\n");
    assert_both("array_argument", &argument, &[], 15);
    let result = format!(
        "fn pick(k: i64) -> [i64; 3] {{ {MATCH} }}\nfn score() -> i64 {{ let v = pick(2); v[1] }}\n"
    );
    assert_both("array_result", &result, &[], 5);
    let store =
        format!("fn score() -> i64 {{ let k = 1; let mut v = {IF}; v[1] = 7; v[0] + v[1] }}\n");
    assert_both("array_store", &store, &[], 8);
}

/// Beside a list, with another length, with a part that is no constant or with a written list
/// type, the literal is a list, and a loop and a call read it as one.
#[test]
fn a_list_beside_a_literal_stays_a_list() {
    let total = "fn total(a: array<i64>) -> i64 { let mut t = 0; for x in a { t = t + x; } t }\n";
    let values = [
        ("list", "if k == 1 { xs } else { [4, 5, 6] }"),
        ("length", "if k == 1 { [1, 2, 3] } else { [4, 5] }"),
        ("variable", "if k == 1 { [k, 2, 3] } else { [4, 5, 6] }"),
    ];
    for (name, value) in values {
        let main = format!(
            "{total}fn score() -> i64 {{ let k = 1; let xs: array<i64> = [1, 2, 3]; \
             let v = {value}; total(v) }}\n"
        );
        assert_both(&format!("list_{name}"), &main, &[], 6);
    }
    let written = format!(
        "fn score() -> i64 {{ let k = 1; let v: array<i64> = {IF}; v[1] * 10 + v.len() }}\n"
    );
    assert_both("list_written", &written, &[], 23);
    let block = format!("fn score() -> i64 {{ let k = 1; let v: [i64; 3] = {BLOCK}; v[0] }}\n");
    assert_both("array_written", &block, &[], 1);
}

/// The result, a parameter and a field that are written as a list get one, also from two literals
/// of one length: the build stopped at them.
#[test]
fn a_place_that_is_written_as_a_list_gets_a_list() {
    let braces = format!("{{ {IF} }}");
    let parens = format!("({IF})");
    let values = [
        ("if", IF),
        ("match", MATCH),
        ("nested", NESTED),
        ("braces", &braces),
        ("parens", &parens),
    ];
    let field = |list: &str, value: &str| {
        format!(
            "struct Held {{ v: {list} }}\nfn pick(k: i64) -> Held {{ Held {{ v: {value} }} }}\n"
        )
    };
    let argument = |value: &str| format!("fn pick(k: i64) -> i64 {{ last({value}) }}\n");
    for (form, value) in values {
        let last = "fn last(v: Vec<i64>) -> i64 { vec_get(v, 2) + vec_len(v) }\n";
        let result = format!("fn pick(k: i64) -> Vec<i64> {{ {value} }}\n");
        let ret = format!("fn pick(k: i64) -> Vec<i64> {{ return {value}; }}\n");
        for (place, pick, read) in [
            ("result", result, "last(pick(2))"),
            ("return", ret, "last(pick(2))"),
            ("argument", argument(value), "pick(2)"),
            ("field", field("Vec<i64>", value), "last(pick(2).v)"),
        ] {
            let main = format!("{last}{pick}fn score() -> i64 {{ {read} }}\n");
            assert_build(&format!("vec_{form}_{place}"), &main, &[], 9);
        }
        let last = "fn last(v: array<i64>) -> i64 { v[2] + v.len() }\n";
        for (place, pick, read) in [
            ("argument", argument(value), "pick(2)"),
            ("field", field("array<i64>", value), "last(pick(2).v)"),
        ] {
            let main = format!("{last}{pick}fn score() -> i64 {{ {read} }}\n");
            assert_both(&format!("array_{form}_{place}"), &main, &[], 9);
        }
    }
}

/// The loop read the array of before its first round: 6 for each of the first two.
#[test]
fn a_loop_reads_the_elements_that_its_body_stores() {
    let rows = [
        (
            "store",
            "let mut a = [1, 2, 3];",
            "a[2] = 9; s = s + x;",
            12,
        ),
        (
            "branch",
            "let mut a: [i64; 3] = [1, 2, 3];",
            "if x < 5 { a[2] = 9; } s = s + x;",
            12,
        ),
        (
            "inner",
            "let mut a = [1, 2, 3];",
            "for y in a { a[2] = 7; s = s + y; }",
            30,
        ),
        ("one_name", "let x = [1, 2, 3];", "s = s + x;", 6),
        (
            "hidden",
            "let a = [1, 2, 3];",
            "let a = 5; s = s + x + a;",
            21,
        ),
    ];
    for (name, array, body, wanted) in rows {
        let of = if name == "one_name" { "x" } else { "a" };
        let main = format!(
            "fn score() -> i64 {{ {array} let mut s = 0; for x in {of} {{ {body} }} s }}\n"
        );
        assert_both(&format!("loop_{name}"), &main, &[], wanted);
    }
    let after = "fn score() -> i64 { let mut a = [1, 2, 3]; let mut i = 0;\n \
                 for x in a { a[i] = x * 2; i = i + 1; } a[0] + a[1] + a[2] }\n";
    assert_both("loop_after", after, &[], 12);
}

#[test]
fn a_loop_whose_body_assigns_the_array_is_refused() {
    let main = "fn score() -> i64 { let mut a = [1, 2, 3]; let mut s = 0;\n \
                for x in a { a = [7, 8, 9]; s = s + x; } s }\n";
    assert_refused(
        "loop_assigns",
        main,
        &[],
        &["a fixed array that its body assigns"],
    );
}

/// The size of a tensor that is only a name, beside a `main`: nothing reads it.
#[test]
fn a_tensor_with_a_named_size_beside_a_main_builds() {
    for (name, values) in [
        ("alone", "let x: Tensor[f32,(N)] = 1;"),
        ("integers", "let x: Tensor[i64,(2,N)] = 0;"),
        ("sum", "let x: Tensor[f32,(N)] = 1;\nlet y = x + 1;"),
        ("compared", "let x: Tensor[f32,(N)] = 1;\nlet y = x > 0;"),
    ] {
        let main = format!("{values}\nfn score() -> i64 {{ 3 }}\n");
        assert_build(&format!("named_size_{name}"), &main, &[], 3);
    }
}
