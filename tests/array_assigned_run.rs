// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name of an array that is assigned again holds the length of the new value, or none: a loop
//! over it never counts with the length of an older literal.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test array_assigned_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, assert_refused, eval_passes};

/// `score()` of `decls` and `body` is `want`, built and run.
fn built(stem: &str, decls: &str, body: &str, want: i64) {
    let main = format!("{decls}\nfn score() -> i64 {{\n {body}\n}}\n");
    assert_build(&format!("array_assigned_{stem}"), &main, &[], want);
}

/// [`built`], and `mindc test` gives the same value.
fn both(stem: &str, decls: &str, body: &str, want: i64) {
    built(stem, decls, body, want);
    let main = format!("{decls}\nfn score() -> i64 {{\n {body}\n}}\n");
    let (ok, log) = eval_passes(&format!("array_assigned_{stem}_test"), &main, &[], want);
    assert!(ok, "{stem}: mindc test must give {want}:\n{log}");
}

const SUM: &str = "let mut r: i64 = 0\n for v in a { r = r + v }\n return r";

/// Mutant: the assignment leaves the length of the older literal (15, 15, 77 and 4).
#[test]
fn a_loop_counts_the_new_literal() {
    for (stem, lets, want) in [
        ("longer", "let mut a = [1, 2, 3]\n a = [4, 5, 6, 7]", 22),
        (
            "declared",
            "let mut a: [i64; 3] = [1, 2, 3]\n a = [4, 5, 6, 7]",
            22,
        ),
        (
            "second",
            "let c = [1, 2, 3]\n let mut a = c\n a = [4, 5, 6, 7]",
            22,
        ),
        ("shorter", "let mut a = [1, 2, 3]\n a = [4, 5]", 9),
        ("one", "let mut a = [0]\n a = [4, 5]", 9),
        ("same", "let mut a = [1, 2, 3]\n a = [4, 5, 6]", 15),
    ] {
        both(stem, "", &format!("{lets}\n {SUM}"), want);
    }
}

/// Mutant: the length stays after `a = w`, and the loop reads a record as a literal.
#[test]
fn a_loop_counts_the_new_record() {
    let w = "let w: array<i64> = [4, 5]\n let mut a = [1, 2, 3]";
    both("record", "", &format!("{w}\n a = w\n {SUM}"), 9);
    let inner = "if w.len() > 0 { for v in a { r = r + v } }\n return r";
    both(
        "record_read_in_if",
        "",
        &format!("{w}\n a = w\n let mut r: i64 = 0\n {inner}"),
        9,
    );
    let arms = "if w.len() > 0 { a = w } else { a = w }";
    both(
        "record_in_both_arms",
        "",
        &format!("{w}\n {arms}\n {SUM}"),
        9,
    );
}

/// Mutant: a read after `a = [1, 2]` still asks a record (the build stops).
#[test]
fn a_read_follows_a_new_literal() {
    let decl =
        "fn f(x: i64) -> i64 {\n let mut a = [x, 7]\n a = [1, 2]\n return a[0] * 10 + a[1]\n}";
    both("read_after_record", decl, "return f(3)", 12);
    let wide = "fn f(x: u64) -> u64 {
 let mut a = [x, 7]
 a = [18446744073709551615, 1]
 let b = a
 return a[0] / 9223372036854775807 + b[0] / 9223372036854775807
}";
    built("read_after_record_u64", wide, "return f(3) as i64", 4);
}

/// Mutant: an assignment inside of a branch changes nothing behind it (15 for 22). The right
/// neighbour writes a literal of the same length and keeps its loop.
#[test]
fn a_branch_ends_a_length_that_it_may_change() {
    let start = "let mut a = [1, 2, 3]\n let c: i64 = 1";
    let longer = "if c > 0 { a = [4, 5, 6, 7] } else { a = [1, 1, 1, 1] }";
    assert_refused(
        "array_assigned_branch_longer",
        &format!("fn score() -> i64 {{\n {start}\n {longer}\n {SUM}\n}}\n"),
        &[],
        &["vec_len"],
    );
    built(
        "branch_same",
        "",
        &format!("{start}\n if c > 0 {{ a = [4, 5, 6] }}\n {SUM}"),
        15,
    );
}

/// The element of a literal with a computed `u64` element is read as a `u64`: a division, a
/// comparison, a remainder and a cast to `f64`, also through a second name. Mutant: the element
/// type is not written and all of them are signed (0 for 31).
#[test]
fn an_element_keeps_its_sign() {
    let decl = "fn f(x: u64) -> i64 {
 let a = [x, 7]
 let b = a
 let mut r: i64 = 0
 if a[0] / 4611686018427387904 == 2 { r = r + 1 }
 if a[0] > a[1] { r = r + 2 }
 if a[0] % 10 == 8 { r = r + 4 }
 if (a[0] as f64) > 1.0 { r = r + 8 }
 if b[0] / 4611686018427387904 == 2 { r = r + 16 }
 return r
}";
    both("unsigned", decl, "return f(9223372036854775808)", 31);
    let numbers = "fn f(x: u64) -> i64 {
 let a = [x, 18446744073709551615, 1 << 2]
 let mut r: i64 = 0
 if a[0] / 4611686018427387904 == 2 { r = r + 1 }
 if a[1] / 4611686018427387904 == 3 { r = r + 2 }
 return r + a[2] as i64
}";
    both("numbers", numbers, "return f(9223372036854775808)", 7);
    let narrow = "fn f(x: u8) -> i64 {\n let a = [x, 100]\n return ((a[0] + a[1]) / 2) as i64\n}";
    both("narrow", narrow, "return f(200)", 22);
}

/// The right neighbour: a signed element beside a literal number stays signed.
#[test]
fn a_signed_element_stays_signed() {
    let decl = "fn f(y: i64) -> i64 {\n let a = [y, 7]\n return 0 - a[0] / 2\n}";
    both("signed", decl, "return f(0 - 9)", 4);
}

const ROW: &str = "const row: map<i64, i64> = {1: 10, 2: 20};\nstruct R { len: i64 }";

/// A name that a pattern or a tuple `let` binds is not the constant of that name. Mutant: the
/// binding has no type and `row.len()` asks the constant (0 for 5).
#[test]
fn a_bound_name_hides_a_constant_map() {
    let text = "fn mk() -> Option<String> { return Some(\"abcde\") }";
    let matched = "return match mk() { Some(row) => row.len(), None => 0 }";
    built("const_match", &format!("{ROW}\n{text}"), matched, 5);
    let own = "fn mk() -> Option<R> { return Some(R { len: 5 }) }";
    let field = "return match mk() { Some(row) => row.len, None => 0 }";
    built("const_field", &format!("{ROW}\n{own}"), field, 5);
    let pair = "fn mk() -> (String, i64) { return (\"abcde\", 1) }";
    let lets = "let (row, b) = mk()\n return row.len() + b";
    built("const_tuple", &format!("{ROW}\n{pair}"), lets, 6);
}

/// The right neighbours: a bound map of the same type, and the constant itself.
#[test]
fn a_bound_map_and_the_constant_stay() {
    let mk = "fn mk() -> Option<map<i64, i64>> {\n let m: map<i64, i64> = {1: 7, 3: 9}\n \
              return Some(m)\n}";
    let matched = "return match mk() { Some(row) => row.get(1) + row.len(), None => 0 }";
    built("const_map_bound", &format!("{ROW}\n{mk}"), matched, 9);
    built("const_read", ROW, "return row.get(1) + row.len()", 12);
}
