// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The value that means "no list" counts by its value, however it is written, and beside an arm
//! it leaves the list literal of the other arm a list.
//!
//! Only the bare `0` was taken: a constant, a name or an expression of the value 0, and the mark
//! -1, were refused. Beside a `0` a list literal in an arm was read as the handle of a list.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test list_none_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{legs, project_parity};

const T: &str = "list_none_run";

const ITEMS: &str = "const NONE: i64 = 0
const FIVE: i64 = 5
struct N { next: array<i64>, v: i64 }
fn f(a: array<i64>) -> i64 { return 6 }
fn h(a: array<i64>) -> i64 { return a[0] }
fn none() -> array<i64> { return NONE }
fn zero() -> i64 { return 0 }
";

/// A body of `score` and the value that it returns.
const RIGHT: &[(&str, &str, i32)] = &[
    (
        "constant_in_a_field",
        "let n = N { next: NONE, v: 6 }\n return n.v;",
        6,
    ),
    (
        "name_in_a_field",
        "let end = 0\n let n = N { next: end, v: 6 }\n return n.v;",
        6,
    ),
    ("constant_argument", "return f(NONE);", 6),
    ("constant_result", "return f(none());", 6),
    ("cast_of_zero", "return f(0 as i64);", 6),
    ("difference", "return f(1 - 1);", 6),
    ("minus_zero", "return f(-0);", 6),
    ("cleared_mark", "return f(-1 as i64) + f(-1) - 6;", 6),
    ("name_that_may_change", "let mut k = 0\n return f(k);", 6),
    ("computed", "return f(zero());", 6),
    (
        "zero_for_a_map_that_is_made_later",
        "let mut m: map<i64, i64> = 0\n m = { 7: 3 }\n return m.get(7) + 10;",
        13,
    ),
    (
        "zero_for_a_set",
        "let mut s: set<i64> = 0\n s = { 7 }\n return s.contains(7) + 12;",
        13,
    ),
    (
        "raw_memory_that_nothing_reads",
        "let a: array<i64> = __mind_vec_zeroed(3)\n return 5;",
        5,
    ),
    (
        "literal_beside_zero",
        "let c = 1\n let a: array<i64> = if c == 1 { [3] } else { 0 }\n return a[0];",
        3,
    ),
    (
        "zero_chosen",
        "let c = 2\n let a: array<i64> = if c == 1 { [3] } else { 0 }\n \
         if a as i64 == 0 { return 7; }\n return 2;",
        7,
    ),
    (
        "match_beside_zero",
        "let c = 1\n let a: array<i64> = match c { 1 => [3], _ => 0 }\n return a[0];",
        3,
    ),
    (
        "argument_beside_zero",
        "let c = 1\n return h(if c == 1 { [3] } else { 0 });",
        3,
    ),
    (
        "argument_first_arm_zero",
        "let c = 2\n return h(if c == 1 { 0 } else { [3] });",
        3,
    ),
    (
        "argument_beside_a_constant",
        "let c = 1\n return h(if c == 1 { [3] } else { NONE });",
        3,
    ),
    (
        "argument_beside_a_block",
        "let c = 1\n return h(match c { 1 => [3], _ => { 0 } });",
        3,
    ),
    (
        "field_beside_zero",
        "let c = 1\n let n = N { next: if c == 1 { [3] } else { 0 }, v: 6 }\n return n.next[0];",
        3,
    ),
];

/// A body of `score` that stays refused: the value is surely another number.
const WRONG: &[(&str, &str)] = &[
    ("five", "return f(5);"),
    ("constant_five", "return f(FIVE);"),
    ("difference_of_one", "return f(2 - 1);"),
    (
        "name_of_three",
        "let end = 3\n let n = N { next: end, v: 6 }\n return n.v;",
    ),
    ("float_zero", "return f(0.0);"),
    ("minus_two", "return f(-2);"),
];

fn program(body: &str) -> String {
    format!("{ITEMS}fn score() -> i64 {{\n    {body}\n}}\n")
}

#[test]
fn a_right_program_keeps_its_value() {
    let mut wrong = Vec::new();
    for (name, body, want) in RIGHT {
        let built = format!(
            "{}fn main() -> i64 {{ if score() == {want} {{ return 1; }}\n return 2; }}\n",
            program(body)
        );
        let (rc, out) = legs::check(T, name, &built);
        if rc != 0 {
            wrong.push(format!("{name}: check {out}"));
            continue;
        }
        match legs::mlir_exit(T, name, &built) {
            Some(status) if status != 1 => wrong.push(format!("{name}: the build gives {status}")),
            _ => {}
        }
        // `mindc test` does not run a map or a set that is made after a 0, as 0.10.6 did not.
        if name.starts_with("zero_for_a_") {
            continue;
        }
        let test = format!(
            "{}#[test]\nfn t() {{ assert score() == {want}; }}\n",
            program(body)
        );
        let (rc, out) = legs::eval_test(T, name, &test);
        if rc != 0 || !out.contains("1 passed; 0 failed") {
            wrong.push(format!("{name}: test {out}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn another_number_is_no_list() {
    let mut wrong = Vec::new();
    for (name, body) in WRONG {
        let (rc, out) = legs::check(T, name, &program(body));
        if rc == 0 || !out.contains("cannot hold a number") {
            wrong.push(format!("{name}: rc {rc}\n{out}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A row of a list of lists takes no mark, and a result takes no literal 0: each was read as
/// the handle of a list.
#[test]
fn a_zero_that_would_be_read_at_once_stays_refused() {
    let row = program("let m: array<array<i64>> = [[1], 0]\n return m[1][0];");
    let (rc, out) = legs::check(T, "zero_row", &row);
    assert!(
        rc != 0 && out.contains("cannot hold a number"),
        "{rc}: {out}"
    );
    let result = format!(
        "fn zeroed() -> array<i64> {{ return 0 }}\n{}",
        program("return 6;")
    );
    let (rc, out) = legs::check(T, "zero_result", &result);
    assert!(rc != 0 && out.contains("E2032"), "{rc}: {out}");
}

/// Raw memory in a list name that is read stays refused.
#[test]
fn raw_memory_that_is_read_is_no_list() {
    for body in [
        "let a: array<i64> = __mind_vec_zeroed(3)\n return a.len();",
        "let a: array<i64> = __mind_vec_zeroed(3)\n return a[0];",
    ] {
        let (rc, out) = legs::check(T, "raw_read", &program(body));
        assert!(
            rc != 0 && out.contains("address of raw memory"),
            "{rc}: {out}"
        );
    }
}

/// An integer that only the run knows is taken, with a warning.
#[test]
fn a_computed_integer_is_taken_with_a_warning() {
    let body = "let mut k = 0\n return f(k) + f(zero()) - 6;";
    let (rc, out) = legs::check(T, "computed_warned", &program(body));
    assert_eq!(
        (rc, out.matches("takes this integer").count()),
        (0, 2),
        "{out}"
    );
}

/// "No list" by the constant of an imported file, as by one of the same file. `check` accepted it
/// and the build refused it.
#[test]
fn a_constant_of_another_file_is_no_list() {
    const KIT: &[(&str, &str)] = &[(
        "kit",
        "pub const NULL: i64 = 0;\npub const FIVE: i64 = 5;\n",
    )];
    const HEAD: &str = "import kit;\nstruct N { next: Vec<i64>, v: i64 }\n\
        fn f(v: array<i64>) -> i64 { if v as i64 == 0 { return 6; } return 1; }\n";
    let main = format!(
        "{HEAD}fn g() -> Vec<i64> {{ return kit.NULL; }}\n\
         fn score() -> i64 {{\n    let n = N {{ next: kit.NULL, v: 6 }};\n    \
         let mut v: Vec<i64> = kit.NULL;\n    let a = g();\n    \
         if n.next as i64 != 0 {{ return 1; }}\n    if v as i64 != 0 {{ return 2; }}\n    \
         if a as i64 != 0 {{ return 3; }}\n    return n.v + f(kit.NULL);\n}}"
    );
    let (rc, out) = project_parity::check("list_none_kit", &main, KIT);
    assert_eq!(rc, 0, "{out}");
    project_parity::assert_both("list_none_kit", &main, KIT, 12);
    for (name, item) in [
        (
            "field",
            "fn score() -> i64 { let n = N { next: kit.FIVE, v: 6 }; return n.v; }",
        ),
        ("argument", "fn score() -> i64 { return f(kit.FIVE); }"),
        (
            "result",
            "fn g() -> Vec<i64> { return kit.FIVE; }\nfn score() -> i64 { return 6; }",
        ),
        (
            "let",
            "fn score() -> i64 { let mut v: Vec<i64> = kit.FIVE; return 6; }",
        ),
    ] {
        // Known limit: `check` accepts these with a warning (none for a result) and only the build
        // refuses.
        let program = format!("{HEAD}{item}");
        let (rc, out) = project_parity::check(&format!("list_five_{name}"), &program, KIT);
        assert_eq!(rc, 0, "{name}:\n{out}");
        let warned = out.contains("takes this integer");
        assert_eq!(warned, name != "result", "{name}:\n{out}");
        let needles = ["[E2001]", "cannot hold a number"];
        let stem = format!("list_five_build_{name}");
        project_parity::assert_refused(&stem, &program, KIT, &needles);
    }
}

/// `f(c)` with `l` a `Vec` of the one element 3; `go` gives `f(1) + f(2)`.
fn handle(body: &str) -> String {
    format!(
        "struct R {{ x: i64 }}\nfn f(c: i64) -> i64 {{\n    \
         let l: Vec<i64> = vec_push(vec_new(), 3)\n    {body}\n}}\n\
         fn main() -> i64 {{ return f(1) + f(2); }}\n"
    )
}

/// The number 0 beside a `Vec` handle, in a branch or in an assignment, is "no Vec": the value is
/// compared with 0 and cast to `i64`. `mindc test` runs no `Vec`.
#[test]
fn a_zero_beside_a_vec_handle_is_no_vec() {
    const READ: &str = "if a == 0 { return 9; }\n return vec_get(a, 0);";
    let rows = [
        (
            "if",
            "let a = if c == 1 { vec_push(vec_new(), 3) } else { 0 }",
            12,
        ),
        (
            "match",
            "let a = match c { 1 => vec_push(vec_new(), 3), _ => 0 }",
            12,
        ),
        ("first_let", "let mut a = 0\n if c == 1 { a = l; }", 12),
        (
            "zero_again",
            "let mut a = 0\n a = l\n if c == 2 { a = 0; }",
            12,
        ),
        (
            "in_a_loop",
            "let mut a = 0\n let mut i = 0\n \
          while i < c { if a == 0 { a = l; } i = i + 1; }",
            6,
        ),
    ];
    let mut wrong = Vec::new();
    let cast = "let a = if c == 1 { l } else { 0 }\n if a as i64 != 0 { return vec_get(a, 0); }\n \
                return 9;";
    let rows = rows
        .iter()
        .map(|(name, body, want)| (*name, format!("{body}\n {READ}"), *want))
        .chain([("cast", cast.to_string(), 12)]);
    for (name, body, want) in rows {
        let (rc, out) = legs::check(T, &format!("vec_{name}"), &handle(&body));
        if rc != 0 {
            wrong.push(format!("{name}: check {out}"));
            continue;
        }
        match legs::mlir_exit(T, &format!("vec_{name}"), &handle(&body)) {
            Some(status) if status != want => {
                wrong.push(format!("{name}: the build gives {status}"))
            }
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Two real types stay refused: another number, `false` or a record beside a list, and an
/// operator that reads the handle as a number.
#[test]
fn another_value_beside_a_vec_handle_stays_refused() {
    let mut wrong = Vec::new();
    for (name, body) in [
        ("five", "let a = if c == 1 { l } else { 5 }"),
        ("false", "let a = if c == 1 { l } else { false }"),
        ("record", "let a = if c == 1 { l } else { R { x: 1 } }"),
        ("first_five", "let mut a = 5\n if c == 1 { a = l; }"),
        (
            "five_after_the_first",
            "let mut a = 0\n a = 5\n if c == 1 { a = l; }",
        ),
        (
            "five_at_the_end",
            "let mut a = 0\n if c == 1 { a = l; }\n a = 5",
        ),
    ] {
        let program = handle(&format!("{body}\n if a == 0 {{ return 9; }}\n return 1;"));
        let (rc, out) = legs::check(T, &format!("two_{name}"), &program);
        if rc == 0 || !out.contains("E2005") {
            wrong.push(format!("{name}: rc {rc}\n{out}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A `Vec` handle of a branch or an assignment in a sum that nothing reads: the build gives the
/// value of 0.10.6, `f(1) + f(2)`. Known limit: both are accepted, where a refusal would be right.
#[test]
fn a_sum_that_nothing_reads_keeps_the_value() {
    for (name, body, warned) in [
        (
            "sum",
            "let a = if c == 1 { l } else { 0 }\n let b = a + 1",
            true,
        ),
        // Known limit: no message where the 0 stands in the first `let` and nothing reads `b`.
        (
            "sum_of_a_first_zero",
            "let mut a = 0\n if c == 1 { a = l; }\n let b = a + 1",
            false,
        ),
    ] {
        let program = handle(&format!("{body}\n if a == 0 {{ return 9; }}\n return 1;"));
        let (rc, out) = legs::check(T, &format!("kept_{name}"), &program);
        assert_eq!(rc, 0, "{name}:\n{out}");
        assert_eq!(out.contains("value_change"), warned, "{name}:\n{out}");
        if let Some(status) = legs::mlir_exit(T, &format!("kept_{name}"), &program) {
            assert_eq!(status, 10, "{name}");
        }
    }
}
