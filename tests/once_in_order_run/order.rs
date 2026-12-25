// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The order in which the parts run: a tuple `let`, operands, an index and record fields.

use super::all_exit_as_wanted;

/// The value of a tuple `let` keeps what it assigns, as the value of a plain `let` does.
const TUPLE_LET: &[(&str, &str, i32)] = &[
    (
        "a_branch_of_the_value_of_a_tuple_let_assigns",
        "fn main() -> i64 {
    let mut s: i64 = 1
    let c: i64 = 4
    let (a, b) = if c > 2 { s = 50; (1, 2) } else { (3, 4) }
    return s + a + b
}
",
        53,
    ),
    (
        "a_tuple_let_in_a_branch",
        "fn main() -> i64 {
    let c: i64 = 1;
    let mut s: i64 = 1;
    if c == 1 {
        let (a, b) = if c > 0 { s = 5; (1, 2) } else { (3, 4) };
        s = s + a + b;
    }
    return s;
}
",
        8,
    ),
    (
        "a_tuple_let_in_a_loop",
        "fn main() -> i64 {
    let mut total: i64 = 0;
    let mut i: i64 = 0;
    while i < 4 {
        let (a, b) = if i < 2 { total = total + 10; (1, 2) } else { (3, 4) };
        total = total + a + b;
        i = i + 1
    }
    return total
}
",
        40,
    ),
    (
        "a_tuple_let_that_binds_the_name_it_assigns",
        "fn main() -> i64 {
    let mut s: i64 = 1;
    let mut r: i64 = 0;
    if s == 1 {
        let (s, b) = if s > 0 { s = 50; (1, 2) } else { (3, 4) };
        r = s + b;
    }
    return s + r;
}
",
        53,
    ),
    (
        "control_a_tuple_let_whose_value_assigns_nothing",
        "fn main() -> i64 {
    let mut s: i64 = 1;
    let (a, b) = if s > 0 { (1, 2) } else { (3, 4) };
    return s + a + b;
}
",
        4,
    ),
];

#[test]
fn the_value_of_a_tuple_let_keeps_its_assignments() {
    all_exit_as_wanted(TUPLE_LET);
}

/// Operands run from left to right: one that stores, returns or walks a list is not overtaken.
const OPERANDS: &[(&str, &str, i32)] = &[
    (
        "a_right_operand_of_and_that_assigns_gives_a_truth_value",
        "fn main() -> i64 {
    let mut s: i64 = 1;
    let r: i64 = (s > 0 && { s = 5; 2 }) as i64;
    return s * 10 + r;
}
",
        51,
    ),
    (
        "a_return_in_an_earlier_operand_runs_first",
        "struct P { x: i64 }
fn f(p: P, c: i64) -> i64 {
    let mut s: i64 = 0;
    let r: i64 = { if c > 0 { return 1; } 2 } + { p.x = 9; s = 3; 4 };
    return r + s;
}
fn main() -> i64 {
    let p = P { x: 5 };
    let r: i64 = f(p, 1);
    return p.x * 10 + r;
}
",
        51,
    ),
    (
        "a_field_store_in_an_earlier_operand_runs_first",
        "struct P { x: i64 }
fn main() -> i64 {
    let mut s: i64 = 0;
    let mut p = P { x: 1 };
    let r: i64 = { p.x = 7; 2 } + { s = p.x; 3 };
    return s * 10 + r;
}
",
        75,
    ),
    (
        "a_for_each_in_an_earlier_operand_reads_first",
        "fn main() -> i64 {
    let mut s: i64 = 0;
    let xs: array<i64> = [1, 2];
    let mut ys: array<i64> = xs;
    let r: i64 = { let mut t: i64 = 0; for x in xs { t = t + x; } t } + { ys[0] = 40; s = 1; 1 };
    return r;
}
",
        4,
    ),
    // Closed before this file: a guarded `None` is a test of the variant.
    (
        "a_guard_that_assigns_under_a_bare_none",
        "fn main() -> i64 {
    let mut s: i64 = 1;
    let o: Option<i64> = Some(3);
    let r: i64 = match o { None if { s = 5; s } == 5 => s, Some(v) => v, None => 0, };
    return r;
}
",
        3,
    ),
];

#[test]
fn operands_run_from_left_to_right() {
    all_exit_as_wanted(OPERANDS);
}

/// An index that calls runs once, and the fields of a record run as they are written.
const WRITTEN: &[(&str, &str, i32)] = &[
    (
        "an_index_that_calls_in_a_mutator_of_an_element",
        "struct Reg { tables: array<map<i64, i64>> }
fn next(c: array<i64>) -> i64 {
    c[0] = c[0] + 1;
    return c[0] - 1;
}
fn fill(r: Reg, c: array<i64>) -> i64 {
    r.tables[next(c)].insert(5, 100);
    return c[0];
}
fn main() -> i64 {
    let m: map<i64, i64> = {};
    let k: map<i64, i64> = {};
    let r: Reg = Reg { tables: [m, k] };
    let c: array<i64> = [0];
    return fill(r, c);
}
",
        1,
    ),
    (
        "the_fields_of_a_record_run_as_written",
        "struct P { x: i64, y: i64 }
fn bump(p: i64) -> i64 {
    let v: i64 = __mind_load_i64(p) + 1;
    __mind_store_i64(p, v);
    return v;
}
fn main() -> i64 {
    let p: i64 = __mind_alloc(8);
    __mind_store_i64(p, 0);
    let s: P = P { y: bump(p), x: bump(p) };
    return s.x * 10 + s.y;
}
",
        21,
    ),
    (
        "the_fields_of_a_variant_run_as_written",
        "enum Shape {
    Rect { w: i64, h: i64 },
    Nil,
}
fn tick(c: i64, v: i64) -> i64 {
    __mind_store_i64(c, __mind_load_i64(c) * 10 + v);
    return v;
}
fn main() -> i64 {
    let c: i64 = __mind_alloc(8);
    __mind_store_i64(c, 0);
    let e: Shape = Shape::Rect { h: tick(c, 1), w: tick(c, 2) };
    return __mind_load_i64(c);
}
",
        12,
    ),
    (
        "a_field_read_that_an_earlier_written_field_changes",
        "struct P { x: i64, y: i64 }
struct Cell { n: i64 }
fn bump(c: Cell) -> i64 {
    c.n = c.n + 1;
    return c.n;
}
fn main() -> i64 {
    let c = Cell { n: 1 };
    let s: P = P { y: bump(c), x: c.n };
    return s.x * 10 + s.y;
}
",
        22,
    ),
    (
        "control_fields_out_of_order_with_nothing_to_see",
        "struct P { x: i64, y: i64 }
fn main() -> i64 {
    let a: i64 = 3;
    let s: P = P { y: a, x: a + 1 };
    return s.x * 10 + s.y;
}
",
        43,
    ),
];

#[test]
fn an_index_and_the_fields_of_a_record_run_as_written() {
    all_exit_as_wanted(WRITTEN);
}
