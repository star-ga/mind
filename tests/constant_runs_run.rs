// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A constant is worked out at each read of it. One whose function surely prints and that is
//! surely read two times or in a loop is refused; every other one has its value, with a warning
//! where it may print or store.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test constant_runs_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_both, assert_refused, assert_wrong_program, check};

const PICK: &str = "fn pick() -> i64 { print(\"computing\")\n return 8 }\nconst N: i64 = pick()\n";
const DEBUG: &str = "fn choose(debug: i64) -> i64 { if debug == 1 { print(debug) }\n return 8 }\n\
    const N: i64 = choose(0)\n";
const OWN_MEMORY: &str = "fn nine() -> i64 { let p = __mind_alloc(8)\n __mind_store_i64(p, 9)\n \
    return __mind_load_i64(p) }\nconst N: i64 = nine()\n";

/// Where no print surely runs again the constant has the value of release 0.10.6, with a
/// warning; a store into memory that the function made is no print and needs none.
#[test]
fn a_constant_whose_function_may_print_is_built_with_a_warning() {
    let branches = "let k: i64 = 1\n if k == 1 { return N }\n return N";
    for (stem, declarations, body, want, warns) in [
        ("const_one_read", PICK, "return N", 8, true),
        ("const_unread", PICK, "return 2", 2, true),
        ("const_behind_if", DEBUG, "return N + N", 16, true),
        ("const_one_per_way", PICK, branches, 8, true),
        ("const_own_memory", OWN_MEMORY, "return N + N", 18, false),
    ] {
        let main = format!("{declarations}fn score() -> i64 {{\n {body}\n}}");
        assert_both(stem, &main, &[], want);
        let (rc, log) = check(stem, &main, &[]);
        assert_eq!(rc, 0, "{stem}: mindc check\n{log}");
        let said = log.contains("`N` is worked out at each use");
        assert_eq!(said, warns, "{stem}: the warning\n{log}");
    }
}

/// A module has no `main`: a program may call one of its functions alone, so no read of it is
/// sure and the constant has its value.
#[test]
fn a_constant_of_a_module_is_never_refused() {
    let main = "import conf\nfn score() -> i64 { return conf.width() }\n";
    let once = "pub fn width() -> i64 { return N }\npub fn area() -> i64 { return N * N }\n";
    let twice = "pub fn width() -> i64 { return N + N }\n";
    for (stem, reads, want) in [
        ("const_of_a_module", once, 8),
        ("const_module_twice", twice, 16),
    ] {
        let conf = format!("{PICK}{reads}");
        assert_both(stem, main, &[("conf", conf.as_str())], want);
    }
}

/// A condition and the body of a loop can run one time or never, and so can what stands behind `?`.
#[test]
fn a_constant_that_can_be_read_one_time_is_not_refused() {
    let none = "fn none(n: i64) -> Option<i64> { if n > 0 { return Some(n) }\n return None }\n\
        fn sum() -> Option<i64> { return Some(none(0)? + N + N) }\n";
    let behind = format!("{PICK}{none}");
    for (stem, declarations, body) in [
        (
            "const_no_turn",
            PICK,
            "while N > 100 { return 0 }\n return 3",
        ),
        (
            "const_one_turn",
            PICK,
            "let mut n: i64 = 1\n for i in 0..n { n = n + N }\n return n - 6",
        ),
        (
            "const_one_written_turn",
            PICK,
            "let mut n: i64 = 1\n for i in 0..1 { n = n + N }\n return n - 6",
        ),
        (
            "const_left_loop",
            PICK,
            "let mut n: i64 = 1\n for i in 0..10 { n = n + N\n break }\n return n - 6",
        ),
        (
            "const_returned_in_a_loop",
            PICK,
            "let mut n: i64 = 1\n for i in 0..10 { n = n + N\n if n > 3 { return n - 6 } }\n \
             return 0",
        ),
        (
            "const_behind_a_question",
            behind.as_str(),
            "return match sum() { Some(v) => v, None => 3 }",
        ),
    ] {
        let main = format!("{declarations}fn score() -> i64 {{\n {body}\n}}");
        assert_both(stem, &main, &[], 3);
    }
}

#[test]
fn a_constant_that_surely_prints_again_is_refused() {
    let through = format!("{PICK}const M: i64 = N\n");
    let helper = format!("{PICK}fn read_it() -> i64 {{ N }}\n");
    let sum = "let mut t: i64 = 0\n for i in 0..2 { t = t + N }\n t";
    let alias = "struct Pt { n: i64 }\ntype C = Pt\nfn pt_step(p: C) -> i64 { print(p.n)\n 3 }\n\
        const N: i64 = Pt { n: 1 }.step()\n";
    for (stem, declarations, body) in [
        ("const_method_of_an_alias", alias, "N + N"),
        ("const_two_reads", PICK, "N + N"),
        ("const_in_a_loop", PICK, sum),
        ("const_through_a_const", through.as_str(), "M + M"),
        (
            "const_in_a_helper",
            helper.as_str(),
            "read_it() + read_it()",
        ),
    ] {
        let main = format!("{declarations}fn score() -> i64 {{\n {body}\n}}");
        assert_refused(stem, &main, &[], &["is worked out at each use"]);
    }
}

const TICK: &str = "fn tick() -> i64 { print(4)\n return 9 }\nconst K: i64 = tick()\n";

/// A binding hides the constant from its place to the end of its block, not before and not behind.
#[test]
fn a_binding_hides_a_constant_only_in_its_scope() {
    for (stem, body) in [
        ("const_before_a_let", "print(K)\n print(K)\n let K: i64 = 1"),
        (
            "const_behind_a_block",
            "{ let K: i64 = 1 }\n print(K)\n print(K)",
        ),
        (
            "const_before_a_loop",
            "print(K)\n print(K)\n for K in 0..1 { }",
        ),
        (
            "const_in_its_own_let",
            "print(K)\n let K: i64 = K + 1\n print(K)",
        ),
    ] {
        let main = format!("{TICK}fn score() -> i64 {{\n {body}\n return 0\n}}");
        assert_wrong_program(stem, &main, &[], "E2001");
    }
    for (stem, body, want) in [
        ("const_behind_its_let", "let K: i64 = 1\n return K + K", 2),
        (
            "const_read_one_time",
            "print(K)\n let K: i64 = 1\n return K + K",
            2,
        ),
        (
            "const_as_a_part",
            "let (x, K) = (1, 2)\n return x + K + K",
            5,
        ),
        (
            "const_as_a_field",
            "let Cell { n: K } = Cell { n: 2 }\n return K + K",
            4,
        ),
        (
            "const_as_a_counter",
            "let mut s: i64 = 0\n for K in 0..3 { s = s + K + K }\n return s",
            6,
        ),
    ] {
        let main = format!("struct Cell {{ n: i64 }}\n{TICK}fn score() -> i64 {{\n {body}\n}}");
        assert_both(stem, &main, &[], want);
    }
}
