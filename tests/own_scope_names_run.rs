// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A method or a local of the program wins, inside its scope, over an older local or a name
//! that the compiler takes by itself.
//!
//! The lowering and the passes in front of it find a thing by its bare name. A method `byte`
//! of a struct was the low byte of the record address, and a `let` inside a branch kept the
//! type of the parameter of the same name. Each program built and gave a wrong value.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test own_scope_names_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::{legs, mindc_bin, scratch_dir};

use std::process::Command;

const T: &str = "own_scope_names_run";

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

/// A method of the program with a name that the compiler takes first, and the same names used
/// in the compiler's own way.
const METHODS: &[(&str, &str, i32)] = &[
    (
        "byte_of_the_program",
        "struct Cell { v: i64 }
fn cell_byte(c: Cell) -> i64 { c.v + 1 }
fn main() -> i64 {
    let c = Cell { v: 41 };
    c.byte()
}
",
        42,
    ),
    (
        "split_of_the_program",
        "struct Wire { n: i64 }
struct Piece { len: i64, id: i64 }
fn wire_split(w: Wire, k: i64) -> array<Piece> { return [Piece { len: w.n, id: k }]; }
fn main() -> i64 {
    let w = Wire { n: 40 };
    let mut sum: i64 = 0;
    for p in w.split(7) { sum = sum + p.len; }
    sum
}
",
        40,
    ),
    (
        "a_field_named_byte_is_read",
        "struct Cell { byte: i64 }
fn main() -> i64 {
    let c = Cell { byte: 41 };
    c.byte() + 1
}
",
        42,
    ),
    (
        "byte_of_a_number_is_the_low_byte",
        "fn main() -> i64 {
    let c: i64 = 298;
    c.byte()
}
",
        42,
    ),
    (
        "a_struct_method_with_another_name",
        "struct Cell { v: i64 }
fn cell_twice(c: Cell) -> i64 { c.v * 2 }
fn main() -> i64 {
    let c = Cell { v: 21 };
    c.twice()
}
",
        42,
    ),
    (
        "split_of_a_string_gives_strings",
        "import std.string
fn main() -> i64 {
    let s = \"ab+c\";
    let mut n: i64 = 0;
    for part in s.split(\"+\") { n = n + part.len(); }
    n
}
",
        3,
    ),
];

#[test]
fn a_method_of_the_program_wins_over_a_name_of_the_compiler() {
    all_exit_as_wanted(METHODS);
}

const AB: &str = "struct A { x: i64, y: i64 }
struct B { y: i64, x: i64 }
fn bees() -> array<B> { return [B { y: 40, x: 9 }]; }
";

/// A new local that has the name of an outer local of another struct type.
const TYPES: &[(&str, &str, i32)] = &[
    (
        "a_tuple_let_drops_the_outer_type",
        "fn make() -> (B, i64) { return (B { y: 40, x: 9 }, 1); }
fn main() -> i64 {
    let p = A { x: 1, y: 2 };
    let (p, n) = make();
    p.y + n
}
",
        41,
    ),
    (
        "a_tuple_literal_gives_the_types",
        "fn main() -> i64 {
    let p = A { x: 1, y: 2 };
    let (p, n) = (B { y: 40, x: 9 }, p.y);
    p.y + n
}
",
        42,
    ),
    (
        "a_for_each_variable_drops_the_outer_type",
        "fn main() -> i64 {
    let p = A { x: 1, y: 2 };
    let mut sum: i64 = 0;
    for p in bees() { sum = sum + p.y; }
    sum
}
",
        40,
    ),
    (
        "the_outer_local_keeps_its_type_after_the_loop",
        "fn main() -> i64 {
    let p = A { x: 1, y: 2 };
    let mut sum: i64 = 0;
    for p in bees() { sum = sum + p.y; }
    sum + p.y
}
",
        42,
    ),
];

#[test]
fn a_new_local_has_its_own_type() {
    let whole: Vec<(&str, String, i32)> = TYPES
        .iter()
        .map(|(case, body, want)| (*case, format!("{AB}{body}"), *want))
        .collect();
    let table: Vec<(&str, &str, i32)> = whole
        .iter()
        .map(|(case, source, want)| (*case, source.as_str(), *want))
        .collect();
    all_exit_as_wanted(&table);
}

/// A generic function takes its instance from the local that the call reads.
const GENERICS: &[(&str, &str, i32)] = &[
    (
        "a_local_of_a_branch_picks_its_own_instance",
        "fn id<T>(x: T) -> T { x }
fn pick(x: u8) -> i64 {
    let mut r: i64 = 0;
    if x > 0 {
        let x: i64 = 1000;
        r = id(x) / 100;
    }
    r
}
fn main() -> i64 { pick(7) }
",
        10,
    ),
    (
        "a_tuple_let_picks_its_own_instance",
        "fn id<T>(x: T) -> T { x }
fn pick(x: u8) -> i64 {
    let (x, y) = (1000, 0);
    id(x) / 100 + y
}
fn main() -> i64 { pick(7) }
",
        10,
    ),
    (
        "after_the_branch_the_parameter_picks_again",
        "fn id<T>(x: T) -> T { x }
fn pick(x: u8) -> i64 {
    let mut r: i64 = 0;
    if x > 0 { let x: i64 = 3; r = x; }
    let back: u8 = id(x);
    (back as i64) + r
}
fn main() -> i64 { pick(7) }
",
        10,
    ),
    (
        "a_for_each_variable_picks_the_element_type",
        "fn id<T>(x: T) -> T { x }
fn main() -> i64 {
    let x: u8 = 1;
    let xs: array<i64> = [1000];
    let mut s: i64 = x as i64;
    for x in xs { s = s + id(x) / 100; }
    s
}
",
        11,
    ),
];

#[test]
fn a_generic_call_reads_the_local_of_its_scope() {
    all_exit_as_wanted(GENERICS);
}

/// Assignments in operand position: in a module inside a module, and in a match guard.
const OPERANDS: &[(&str, &str, i32)] = &[
    (
        "a_module_in_a_module_runs_its_operands_in_order",
        "module outer {
    module inner {
        fn score() -> i64 {
            let mut s: i64 = 1;
            let r: i64 = { s = 5; 2 } + s;
            return s * 10 + r;
        }
    }
}
fn main() -> i64 { score() }
",
        57,
    ),
    (
        "a_guard_may_assign_a_local_of_its_own",
        "fn main() -> i64 {
    let o: Option<i64> = Some(5);
    let v: i64 = match o { Some(k) if { let mut m: i64 = k; m = m + 1; m } == 6 => k + 1, _ => 0, };
    return v;
}
",
        6,
    ),
    (
        "a_guard_may_assign_a_bound_name_that_the_arm_does_not_read",
        "fn main() -> i64 {
    let o: Option<i64> = Some(5);
    let v: i64 = match o { Some(k) if { k = k + 1; k } == 6 => 9, _ => 0, };
    return v;
}
",
        9,
    ),
];

#[test]
fn an_operand_that_assigns_keeps_its_effect() {
    all_exit_as_wanted(OPERANDS);
}

/// The guard also assigns an outer variable, so it cannot run again for the arm: refused.
#[test]
fn a_guard_that_assigns_a_bound_name_the_arm_reads_is_refused() {
    let source = "fn main() -> i64 {
    let mut s: i64 = 0;
    let o: Option<i64> = Some(5);
    let v: i64 = match o { Some(k) if { k = k + 1; s = 1; k } == 6 => k, _ => 0, };
    return v + s;
}
";
    let (status, text) = legs::check(T, "guard_assigns_a_bound_name", source);
    assert_ne!(status, 0, "{text}");
    assert!(text.contains("E2320"), "{text}");
}

/// A loop variable that started as another name for an outer local.
const LOOPS: &[(&str, &str, i32)] = &[
    (
        "a_match_guard_reads_the_source_of_a_loop_variable",
        "fn main() -> i64 {
    let n: i64 = 5;
    let mut j: i64 = n;
    let mut s: i64 = 0;
    while j > 2 {
        let d: i64 = match s { k if n > 4 => 10, _ => 1 };
        s = s + d;
        j = j - 1;
    }
    return s;
}
",
        30,
    ),
    (
        "a_bitnot_reads_the_source_of_a_loop_variable",
        "fn main() -> i64 {
    let n: i64 = 5;
    let mut j: i64 = n;
    let mut s: i64 = 0;
    while j > 2 {
        s = s + (~n & 15);
        j = j - 1;
    }
    return s;
}
",
        30,
    ),
    (
        "two_loop_variables_from_one_start_stay_two",
        "fn scan(n: i64) -> i64 {
    let mut lo: i64 = n
    let mut hi: i64 = n
    let mut i: i64 = 0
    while i < 6 {
        if i == 2 { lo = 3 }
        if i == 9 { hi = 5 }
        i = i + 1
    }
    return hi * 10 + lo
}
fn main() -> i64 { scan(9) }
",
        93,
    ),
    (
        "two_loop_variables_from_one_local_stay_two",
        "fn main() -> i64 {
    let n: i64 = 4;
    let mut a: i64 = n;
    let mut b: i64 = a;
    let mut i: i64 = 0;
    while i < 3 {
        a = a + 1;
        i = i + 1;
    }
    return a * 10 + b;
}
",
        74,
    ),
];

#[test]
fn a_loop_variable_is_a_value_of_its_own() {
    all_exit_as_wanted(LOOPS);
}

/// A call that no declaration types is refused, also in a `for` body.
#[test]
fn a_generic_call_without_a_type_in_a_for_body_is_refused() {
    let source = "fn id<T>(x: T) -> T { x }
fn make() -> array<i64> { return [2]; }
fn main() -> i64 {
    let mut s: i64 = 0;
    for x in make() { s = s + id(x); }
    s
}
";
    let path = scratch_dir(T).join("generic_call_in_a_for_body.mind");
    std::fs::write(&path, source).expect("write the program");
    let out = Command::new(mindc_bin())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", path.with_extension("bin").display()))
        .arg(&path)
        .output()
        .expect("spawn mindc build");
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("cannot be monomorphized"), "{text}");
}
