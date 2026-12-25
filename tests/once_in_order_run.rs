// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each part of an expression runs one time and in the order that is written.
//!
//! The end of a range `for` and the value of a `match` are worked out once. A tuple `let` keeps
//! the assignments of its value. Operands and the fields of a record run from left to right.
//! Each program here gave another value, or was accepted and lost a change, and said nothing.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test once_in_order_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "once_in_order_run/order.rs"]
mod order;

use common::legs;

const T: &str = "once_in_order_run";

/// Build each program of `table`, run it, and report every exit status that is not the wanted one.
fn all_exit_as_wanted(table: &[(&str, &str, i32)]) {
    let mut wrong = Vec::new();
    for (case, source, want) in table {
        match legs::mlir_exit(T, case, source) {
            Some(status) if status != *want => wrong.push(format!("{case}: {status}, not {want}")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The end of a range and the value of a `match` are evaluated once.
const ONCE: &[(&str, &str, i32)] = &[
    (
        "a_call_below_an_if_in_the_end_of_a_range",
        "struct Cell { n: i64 }
fn take(c: Cell) -> i64 {
    c.n = c.n - 1;
    return c.n;
}
fn main() -> i64 {
    let c = Cell { n: 5 };
    let k = c.n;
    let mut count = 0;
    for i in 0..(if k > 0 { take(c) } else { 0 }) {
        count = count + 1;
    }
    return count * 10 + c.n;
}
",
        44,
    ),
    (
        "a_call_below_a_question_mark_as_the_value_of_a_match",
        "struct Cell { n: i64 }
fn next(c: Cell) -> Result<i64, i64> {
    c.n = c.n + 1;
    return Ok(c.n);
}
fn pick(c: Cell) -> Result<i64, i64> {
    let r = match next(c)? {
        1 => 10,
        2 => 20,
        _ => 30,
    };
    return Ok(r);
}
fn main() -> i64 {
    let c = Cell { n: 1 };
    let p = pick(c);
    let r = match p { Ok(v) => v, Err(e) => 99, };
    return r + c.n;
}
",
        22,
    ),
    (
        "an_element_in_the_end_of_a_range_that_the_body_stores",
        "fn main() -> i64 {
    let mut a: array<i64> = [6];
    let mut s: i64 = 0;
    for i in 0..a[0] {
        a[0] = a[0] - 1;
        s = s + 1;
    }
    s
}
",
        6,
    ),
    (
        "a_field_in_the_end_of_a_range_that_the_body_stores",
        "struct Bag { n: i64 }
fn main() -> i64 {
    let s = Bag { n: 4 };
    let mut count = 0;
    for i in 0..s.n {
        s.n = s.n - 1;
        count = count + 1;
    }
    return count;
}
",
        4,
    ),
    (
        "a_field_as_the_value_of_a_match_that_a_guard_changes",
        "struct Cell { n: i64 }
fn next(c: Cell) -> i64 {
    c.n = c.n + 1;
    return c.n;
}
fn main() -> i64 {
    let c = Cell { n: 1 };
    let r = match c.n {
        1 if next(c) == 9 => 10,
        1 => 20,
        2 => 30,
        _ => 40,
    };
    return r;
}
",
        20,
    ),
    // Controls: nothing can change the value, so the program is lowered as before.
    (
        "control_a_field_in_the_end_of_a_range_that_stays",
        "struct Bag { n: i64 }
fn main() -> i64 {
    let s = Bag { n: 4 };
    let mut count = 0;
    for i in 0..s.n {
        count = count + 1;
    }
    return count * 10 + s.n;
}
",
        44,
    ),
    (
        "control_a_field_as_the_value_of_a_match_that_stays",
        "struct Cell { n: i64 }
fn main() -> i64 {
    let c = Cell { n: 2 };
    let r = match c.n {
        1 => 20,
        2 => 30,
        _ => 40,
    };
    return r;
}
",
        30,
    ),
];

#[test]
fn the_end_of_a_range_and_the_value_of_a_match_are_evaluated_once() {
    all_exit_as_wanted(ONCE);
}

/// Build each program of `table` and report every one that is not refused with its `needle`.
fn all_refused(table: &[(&str, &str, &str)]) {
    let mut wrong = Vec::new();
    for (case, source, needle) in table {
        let dir = common::scratch_dir(T);
        let path = dir.join(format!("{case}.mind"));
        std::fs::write(&path, source).expect("write the program");
        let out = std::process::Command::new(common::mindc_bin())
            .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
            .arg(format!(
                "--out={}",
                path.with_extension("refused-bin").display()
            ))
            .arg(&path)
            .output()
            .expect("spawn mindc build");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        if out.status.success() || !text.contains(needle) {
            wrong.push(format!("{case}: status {:?}, {text}", out.status.code()));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Accepted before, with a wrong value: a check did not walk there.
const REFUSED: &[(&str, &str, &str)] = &[
    (
        "a_tuple_pattern_in_the_body_of_a_for",
        "fn main() -> i64 {
    let t = (1, 2);
    let mut r: i64 = 0;
    for i in 0..1 {
        r = match t {
            (a, b) => 5,
            _ => 9,
        };
    }
    r
}
",
        "a tuple-destructure",
    ),
    (
        "a_mutator_in_the_end_of_a_range",
        "fn size(s: set<i64>) -> i64 {
    return s.len;
}
fn main() -> i64 {
    let mut s: set<i64> = {};
    let mut n: i64 = 0;
    for i in 0..size(s.add(5)) {
        n = n + 1;
    }
    return n * 10 + s.len;
}
",
        "s.add(...)",
    ),
    (
        "a_mutator_in_a_tail_expression",
        "fn size(s: set<i64>) -> i64 {
    return s.len;
}
fn main() -> i64 {
    let mut s: set<i64> = {};
    size(s.add(5)) * 10 + s.len
}
",
        "s.add(...)",
    ),
    (
        "a_mutator_as_the_value_of_a_function",
        "fn grow(m: map<i64, i64>) -> map<i64, i64> {
    m.insert(5, 70)
}
fn main() -> i64 {
    let a: map<i64, i64> = {};
    let b: map<i64, i64> = grow(a);
    return b.get(5) + b.len;
}
",
        "as the value of a function",
    ),
    (
        "a_mutator_in_braces_as_the_value_of_a_function",
        "fn grow(v: array<i64>) -> i64 {
    { v.push(70) }
}
fn main() -> i64 {
    let v: array<i64> = [];
    return grow(v);
}
",
        "as the value of a function",
    ),
];

/// The same programs with the mutator or the match where it is carried out.
const ACCEPTED: &[(&str, &str, i32)] = &[
    (
        "a_mutator_ends_a_function_that_gives_unit",
        "struct Bag { ids: map<i64, i64>, rows: array<i64> }
type Nothing = unit;
fn put(b: Bag) -> unit { b.ids.insert(1, 7) }
fn put_row(b: Bag) -> unit { b.rows.push(5); }
fn put_two(b: Bag) -> Nothing { b.rows.push(6) }
fn main() -> i64 {
    let m: map<i64, i64> = {};
    let r: array<i64> = [];
    let b = Bag { ids: m, rows: r };
    put(b);
    put_row(b);
    put_two(b);
    return b.ids.get(1) * 10 + b.rows[0] + b.rows[1];
}
",
        81,
    ),
    (
        "control_an_integer_match_in_the_body_of_a_for",
        "fn main() -> i64 {
    let mut r: i64 = 0;
    for i in 0..1 {
        r = match i {
            0 => 5,
            _ => 9,
        };
    }
    r
}
",
        5,
    ),
    (
        "control_a_mutator_as_its_own_statement",
        "fn size(s: set<i64>) -> i64 {
    return s.len;
}
fn main() -> i64 {
    let mut s: set<i64> = {};
    let mut n: i64 = 0;
    s.add(5);
    for i in 0..size(s) {
        n = n + 1;
    }
    return n * 10 + s.len;
}
",
        11,
    ),
    (
        "control_a_mutator_at_the_end_of_a_function_with_no_value",
        "fn grow(m: map<i64, i64>) -> map<i64, i64> {
    m.insert(5, 70);
    m
}
fn fill(v: array<i64>) {
    v.push(3)
}
fn main() -> i64 {
    let a: map<i64, i64> = {};
    let b: map<i64, i64> = grow(a);
    let v: array<i64> = [];
    fill(v);
    return b.get(5) + b.len + v.len;
}
",
        72,
    ),
    (
        "control_a_mutator_alone_in_braces_or_in_parentheses",
        "struct Bag { v: array<i64> }
fn main() -> i64 {
    let mut v: array<i64> = [1];
    let mut s: set<i64> = {};
    let mut b: Bag = Bag { v: [1] };
    let mut i: i64 = 0;
    while i < 20 {
        (v.push(i));
        { v.push(i) }
        { s.add(i) }
        if i > 9 { { b.v.push(i) } }
        i += 1;
    }
    return v.len + s.len + b.v.len + v[40];
}
",
        91,
    ),
];

#[test]
fn what_a_check_did_not_walk_is_refused() {
    all_refused(REFUSED);
    all_exit_as_wanted(ACCEPTED);
}
