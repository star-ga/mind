// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The lists that a body makes inside of a value, the names of a tuple, and what a list place
//! takes.
//!
//! Each refused program gave a wrong value or an unexplained stop: the statements of an `if` value
//! and the names of a tuple `let` were not read, a number stood where a list stands and was
//! followed as an address, a list was handed over with another element type, and lists of floats
//! and two forms of lists of lists stopped in the build.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test list_flow_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs::{self, Native};

const T: &str = "list_flow_run";

const ITEMS: &str = "struct Bank { items: array<i64>, n: i64 }
struct Grid { rows: array<array<i64>> }
fn sum(xs: &[i64]) -> i64 { return xs[0] + xs[1] }
fn first(a: array<i64>) -> i64 { return a[0] }
fn byte(a: array<u8>) -> i64 { return a[0] as i64 }
fn word(xs: &[u32]) -> i64 { return xs[0] as i64 }
fn low(xs: &[u8]) -> i64 { return xs[0] as i64 }
fn both(xs: &[i64]) -> i64 { let (xs, n) = (1, 2); return xs + n }
fn mk(k: i64) -> Bank { return Bank { items: [k, k], n: k } }
fn pair() -> (array<i64>, i64) { let a: array<i64> = [1, 2]; return (a, 2) }
";

/// A right program and the value that `main` returns.
const VALUES: &[(&str, &str, i32)] = &[
    ("tuple_hides_a_slice", "return both([7, 8]);", 3),
    (
        "list_of_an_if_value",
        "let c = 1\n let r = if c == 1 { let a: array<i64> = [10, 20]; sum(a) } else { 0 }\n \
         return r;",
        30,
    ),
    (
        "list_of_a_match_value",
        "let c = 1\n let r = match c { 1 => { let a: array<i64> = [10, 20]\n sum(a) }, _ => 0 }\n \
         return r;",
        30,
    ),
    (
        "outer_list_after_a_hidden_name_in_a_value",
        "let a: array<i64> = [3, 4]\n let c = 1\n \
         let r = if c == 1 { let a: i64 = 1\n a } else { 0 }\n return sum(a) + r;",
        8,
    ),
    (
        "outer_list_after_a_hidden_name_in_a_block",
        "let a: array<i64> = [3, 4]\n { let a: i64 = 1\n print(a) }\n return sum(a);",
        7,
    ),
    (
        "bytes_that_fit",
        "let a: array<u8> = [255, 0]\n return byte(a);",
        255,
    ),
    (
        "tuple_of_lists",
        "let x: array<i64> = [4, 5]\n let (a, n) = (x, 2)\n return sum(a) * n;",
        18,
    ),
    (
        "a_way_into_a_tuple_name",
        "let b: array<i64> = [7, 8]\n let (a, n) = pair()\n a = if n > 1 { b } else { a }\n \
         return first(a);",
        7,
    ),
    (
        "a_match_into_a_tuple_name",
        "let o: Option<i64> = Some(1)\n let b: array<i64> = [6, 8]\n let (a, n) = pair()\n \
         a = match o { Some(v) => b, None => a }\n return first(a) + n;",
        8,
    ),
    (
        "a_way_inside_of_a_value",
        "let a: array<i64> = [7, 8]\n let b: array<i64> = [1]\n \
         let r: i64 = if a.length > 1 { let c: array<i64> = b\n \
         c = if b.length > 0 { a } else { b }\n first(c) } else { 0 }\n return r;",
        7,
    ),
    (
        "row_bound_first",
        "let r: array<i64> = [1, 2]\n let g: array<array<i64>> = [r, r]\n \
         let row: array<i64> = g[1]\n return row[1];",
        2,
    ),
    (
        "element_of_a_row_in_one_step",
        "let r: array<i64> = [1, 2]\n let g: array<array<i64>> = [r, r]\n return g[1][0];",
        1,
    ),
    (
        "element_of_a_row_of_constants",
        "let g: array<array<i64>> = [[1, 2], [3, 4]]\n return g[1][0];",
        3,
    ),
    (
        "row_of_a_field",
        "let r: array<i64> = [9]\n let g: Grid = Grid { rows: [r, r] }\n return g.rows[1][0];",
        9,
    ),
];

fn program(body: &str) -> String {
    format!("{ITEMS}fn main() -> i64 {{\n    {body}\n}}\n")
}

#[test]
fn a_right_program_keeps_its_value() {
    let mut wrong = Vec::new();
    for (name, body, want) in VALUES {
        match legs::mlir_exit(T, name, &program(body)) {
            Some(status) if status != *want => wrong.push(format!("{name}: {status}, not {want}")),
            _ => {}
        }
        match legs::native(T, name, &program(body)) {
            Native::Ran(status) if status != *want => {
                wrong.push(format!("{name}: native {status}, not {want}"));
            }
            Native::Failed(why) => wrong.push(format!("{name}: native {why}")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `mindc test` gives the same values.
#[test]
fn the_evaluator_agrees() {
    let mut tests = String::new();
    for (name, body, want) in VALUES {
        tests += &format!("fn {name}() -> i64 {{\n    {body}\n}}\n");
        tests += &format!("#[test]\nfn t_{name}() {{ assert {name}() == {want}; }}\n");
    }
    let (rc, out) = legs::eval_test(T, "evaluator", &format!("{ITEMS}{tests}"));
    assert_eq!(rc, 0, "{out}");
    assert!(
        out.contains(&format!("{} passed; 0 failed", VALUES.len())),
        "{out}"
    );
}

/// A body of `main`, the text at which each refusal stands, and words of its message.
type Refusal = (
    &'static str,
    &'static str,
    &'static [&'static str],
    &'static str,
);

const SLICE: &str = "is declared as a slice";
const NUMBER: &str = "cannot hold a number";
const SHARED: &str = "so its element type cannot change";

const REFUSALS: &[Refusal] = &[
    (
        "tuple_hides_a_list",
        "let a: array<i64> = [1, 2, 3]\n let (a, b) = (5, 6)\n return sum(a) + b;",
        &["a) + b"],
        SLICE,
    ),
    (
        "number_hides_a_list_in_an_if_value",
        "let c = 1\n let a: array<i64> = [10, 20]\n \
         let r = if c == 1 { let a: i64 = 5\n sum(a) } else { 0 }\n return r;",
        &["a) }"],
        SLICE,
    ),
    (
        "number_hides_a_list_in_a_match_value",
        "let c = 1\n let a: array<i64> = [10, 20]\n \
         let r = match c { 1 => { let a: i64 = 5\n sum(a) }, _ => 0 }\n return r;",
        &["a) }"],
        SLICE,
    ),
    (
        "number_for_a_list_parameter",
        "return first(5);",
        &["5);"],
        NUMBER,
    ),
    (
        "float_for_a_list_parameter",
        "return first(1.5);",
        &["1.5);"],
        NUMBER,
    ),
    (
        "number_for_a_list_field",
        "let b: Bank = Bank { items: 5, n: 1 }\n return b.items[0];",
        &["5, n"],
        NUMBER,
    ),
    (
        "number_stored_in_a_list_field",
        "let c = 1\n let mut b: Bank = if c == 1 { mk(7) } else { mk(8) }\n b.items = 5\n \
         return b.items[0];",
        &["5\n"],
        NUMBER,
    ),
    (
        "number_for_a_list_variable",
        "let a: array<i64> = 5\n return a[0];",
        &["5\n"],
        NUMBER,
    ),
    (
        "other_widths",
        "let a: array<u8> = [250, 251]\n let p = first(a)\n let b: array<i64> = a\n \
         let c: array<i32> = [1, 2]\n let q = first(c)\n let d: array<i64> = [3, 4]\n \
         let s = byte(d)\n let e: array<u8> = d\n return p + q + s;",
        &["d)\n", "d\n return"],
        SHARED,
    ),
];

/// The line and column of the last occurrence of `at` in `source`.
fn place(source: &str, at: &str) -> (usize, usize) {
    let offset = source.rfind(at).unwrap_or_else(|| panic!("no {at:?}"));
    let before = &source[..offset];
    let line = before.matches('\n').count() + 1;
    let column = offset - before.rfind('\n').map_or(0, |end| end + 1) + 1;
    (line, column)
}

#[test]
fn a_wrong_program_is_refused_at_its_place() {
    let mut wrong = Vec::new();
    for (name, body, places, words) in REFUSALS {
        let source = program(body);
        let (rc, out) = legs::check(T, name, &source);
        for at in *places {
            let (line, column) = place(&source, at);
            let head = format!(":{line}:{column}: error: ");
            let said = |l: &str| l.contains(&head) && l.contains(words);
            if rc == 0 || !out.lines().any(said) {
                wrong.push(format!("{name} at {line}:{column}: rc {rc}\n{out}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A value that is computed while the program runs keeps its warning, and a list that goes to a
/// place of its own type has none.
#[test]
fn what_stays_accepted() {
    for (name, body, warns) in [
        (
            "computed_element",
            "let mut m: i8 = 1\n m = 0 - m\n return low([m]);",
            true,
        ),
        (
            "bits_written_as_bits",
            "let a: array<i8> = [0xFF]\n let b: array<u8> = [300 as u8]\n return byte(b);",
            false,
        ),
        (
            "same_element",
            "let a: array<i64> = [3]\n let b: array<i64> = a\n return first(b);",
            false,
        ),
    ] {
        let (rc, out) = legs::check(T, name, &program(body));
        assert_eq!(rc, 0, "{name}: {out}");
        assert_eq!(out.contains("sign_change"), warns, "{name}: {out}");
        assert!(!out.contains("cannot hold"), "{name}: {out}");
    }
}

/// A list of a `u64` and a signed name in a `let` without a written type holds `i64`: a warning
/// at the literal. Mutants: `mixed_list` says nothing; `mixes_signs` skips an unknown type.
#[test]
fn a_list_of_both_signs_warns() {
    for (name, ty, list, warns) in [
        ("signed_behind", "i64", "[x, y]", true),
        ("signed_first", "i64", "([y, x])", true),
        ("narrow_signed", "i32", "[x, y]", true),
        ("literal_behind", "i64", "[x, 1]", false),
        ("literal_first", "i64", "[1, x]", false),
        ("one_sign", "u64", "[x, y]", false),
        (
            "one_of_both",
            "i64",
            "[x, y, if y > 0 { x } else { y }]",
            true,
        ),
    ] {
        let source = format!(
            "fn f(x: u64, y: {ty}) -> i64 {{\n    let v = {list}\n    if v[0] > 5 {{ return 1 }}\n    \
             return 0\n}}\nfn main() -> i64 {{ return f(7, 2) }}\n"
        );
        let (rc, out) = legs::check(T, name, &source);
        assert_eq!(rc, 0, "{name}: {out}");
        assert_eq!(out.contains("the list holds `i64`"), warns, "{name}: {out}");
    }
}
