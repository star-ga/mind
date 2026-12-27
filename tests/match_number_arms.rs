// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `match` on a number that gives a value has an arm for every number.
//!
//! Such a `match` ran no arm and gave 0, without a message. A `match` that stands as a
//! statement gives no value and is not judged.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test match_number_arms`

#![cfg(feature = "std-surface")]

mod common;
use common::legs;

use libmind::parser::parse_with_diagnostics;

const CODE: &str = "match::non_exhaustive";
const NEEDLE: &str = "has no arm for the other numbers; add a `_` arm";

const DECLS: &str = "fn g(v: i64) -> i64 { v }\n";

fn program(body: &str) -> String {
    format!("{DECLS}{body}\n")
}

#[track_caller]
fn refused(body: &str) {
    let Err(found) = parse_with_diagnostics(&program(body)) else {
        panic!("accepted: {body}");
    };
    assert_eq!(found[0].code, CODE, "{body}: {}", found[0].message);
    assert!(
        found[0].message.contains(NEEDLE),
        "{body}: {}",
        found[0].message
    );
    assert_eq!(found.len(), 1, "{body}");
}

#[track_caller]
fn accepted(body: &str) {
    if let Err(found) = parse_with_diagnostics(&program(body)) {
        panic!("{body}: {}: {}", found[0].code, found[0].message);
    }
}

/// Every place where the value of the `match` is read.
#[test]
fn a_match_that_gives_a_value_is_refused() {
    for body in [
        "fn f(x: i64) -> i64 { match x { 1 => 10, 2 => 20 } }",
        "fn f(x: i64) -> i64 { let r = match x { 1 => 10 }; r }",
        "fn f(x: i64) -> i64 { g(match x { 1 => 10 }) }",
        "fn f(x: i64) -> i64 { 1 + match x { 1 => 10 } }",
        "fn f(x: i64) -> i64 { return match x { 1 => 10 }; }",
        "fn f(x: i64) { let mut r = 0; r = match x { 1 => 10 }; }",
        "fn f(x: i64) { g(match x { 1 => 10 }); }",
        "fn f(x: i64) -> i64 { (match x { 1 => 10 }) as i64 }",
        "fn f(x: i64) -> i64 { (match x { 1 => 10 }) }",
        "fn f(x: i64) -> i64 { if x > 0 { match x { 1 => 10 } } else { 2 } }",
        "fn f(x: i64) -> i64 { if x > 0 { 2 } else { match x { 1 => 10 } } }",
        "fn f(x: i64) -> i64 { match x { 1 => match x { 1 => 10 }, _ => 0 } }",
        "fn f(x: i64) -> i64 { match x { 1 => { match x { 1 => 10 } } _ => 0 } }",
        "fn f(x: i64) -> i64 { let r = { match x { 1 => 10 } }; r }",
        "fn f(x: i64) -> i64 { region { match x { 1 => 10 } } }",
        "fn f(x: i64) -> i64 { let n: i64 = 5; let c = |n; x: i64| -> i64 { match x { 1 => n } }; c(x) }",
        "module m {\n pub fn f(x: i64) -> i64 { match x { 1 => 10 } }\n}",
        "struct P { a: i64 }\nimpl T for P {\n fn h(self, x: i64) -> i64 { match x { 1 => 1 } }\n}\ntrait T { fn h(self, x: i64) -> i64 }",
    ] {
        refused(body);
    }
}

/// The patterns that leave a number out.
#[test]
fn patterns_that_leave_a_number_out_are_refused() {
    for body in [
        "fn f(x: i64) -> i64 { match x { -1 => 10, 0 => 20 } }",
        "fn f(x: i64) -> i64 { match x { 0x10 => 10 } }",
        "fn f(x: f64) -> i64 { match x { 1.5 => 10 } }",
        "fn f(x: i64) -> i64 { match x { (7) => 10 } }",
        "fn f(x: i64) -> i64 { match x { 0 => 10, 1 => 20 } }",
        "fn f(x: bool) -> i64 { match x { true => 10 } }",
        "fn f(x: bool) -> i64 { match x { false => 10 } }",
        "fn f(x: bool, k: i64) -> i64 { match x { true => 1, false if k > 0 => 2 } }",
        "fn f(x: i64) -> i64 { match x { true => 1, false => 2, 5 => 3 } }",
        // An arm with a guard covers nothing.
        "fn f(x: i64) -> i64 { match x { 1 => 10, _ if x > 1 => 20 } }",
        "fn f(x: i64) -> i64 { match x { 1 => 10, n if n > 1 => n } }",
        // No arm has a value of its own, and the function gives one.
        "fn f(x: i64) -> i64 { match x { 1 => return 10, 2 => return 20 } }",
    ] {
        refused(body);
    }
}

#[test]
fn a_match_with_an_arm_for_every_value_is_accepted() {
    for body in [
        "fn f(x: i64) -> i64 { match x { 1 => 10, _ => 0 } }",
        "fn f(x: i64) -> i64 { match x { 1 => 10, other => other } }",
        "fn f(x: i64) -> i64 { match x { 1 => 10, (_) => 0 } }",
        "fn f(x: i64) -> i64 { match x { 1 => 10, (_,) => 0 } }",
        "fn f(x: bool) -> i64 { match x { true => 1, false => 2 } }",
        "fn f(x: bool) -> i64 { match x { (false) => 1, (true) => 2 } }",
        "fn f(x: bool) -> i64 { match x { false => 1, true => 2, true => 3 } }",
    ] {
        accepted(body);
    }
}

/// A `match` that stands as a statement gives no value.
#[test]
fn a_match_that_is_a_statement_is_accepted() {
    for body in [
        "fn f(x: i64) -> i64 { match x { 1 => g(1), 2 => g(2) }; 0 }",
        "fn f(x: i64) { match x { 1 => g(1) } }",
        "fn f(x: i64) -> () { match x { 1 => g(1) } }",
        "fn f(x: i64) { if x > 0 { match x { 1 => g(1) } } }",
        "fn f(x: i64) -> i64 { if x > 0 { match x { 1 => g(1) } } 0 }",
        "fn f(x: i64) -> i64 { let mut i = 0; while i < x { match i { 1 => g(1) } i = i + 1; } i }",
        "fn f(x: i64) -> i64 { let mut i = 0; while i < x { i = i + 1; match i { 1 => g(1) } } i }",
        "fn f(x: i64) -> i64 { for i in 0..x { match i { 1 => g(1) } } 0 }",
        "fn f(x: i64) -> i64 { { match x { 1 => g(1) } } 0 }",
        "fn f(x: i64) -> i64 { region { match x { 1 => g(1) } } 0 }",
        "fn f(x: i64) -> i64 { match x { 1 => match x { 1 => g(1) }, _ => g(0) } 0 }",
        "fn f(x: i64) { match x { 1 => { match x { 1 => g(1) } } } }",
        "fn f(x: i64) -> i64 { match x { 1 => return 10, 2 => return 20 } 0 }",
        // The last line of a script.
        "match g(7) { 1 => print(1), 2 => print(2) }",
    ] {
        accepted(body);
    }
}

/// No arm gives a value, so there is none to read, also at the end of a function.
#[test]
fn a_match_whose_arms_give_no_value_is_accepted() {
    for body in [
        "fn f(x: i64) -> i64 { if x > 0 { match x { 1 => { print(1) }, 2 => { print(2) } } } return 0; }",
        "fn f(x: i64) -> i64 { match x { 1 => print(1), 2 => print(2) } }",
        "fn f(x: i64) -> i64 { let mut r = 5; match x { 1 => { r = 9; }, 2 => { r = 8; } } }",
        "fn f(x: i64) -> i64 { match x { 1 => { g(1); }, 2 => { g(2); } } }",
        "fn f(x: i64) -> i64 { match x { 1 => { print(1) }, 2 => return 20 } }",
        "fn f(x: i64) -> i64 { match x { 1 => { if x > 0 { g(1); } }, 2 => { print(2) } } }",
        "fn f(x: i64) -> i64 { match x { 1 => { while x > 5 { g(1); } } } }",
        "fn f(x: i64) -> i64 { match x { n if n > 0 => print(1), n if n < 0 => print(2) } }",
    ] {
        accepted(body);
    }
    // One arm that gives a value is enough.
    for body in [
        "fn f(x: i64) -> i64 { match x { 1 => 10, 2 => { print(2) } } }",
        "fn f(x: i64) -> i64 { match x { 1 => { print(1); 10 }, 2 => { print(2); } } }",
        "fn f(x: i64) -> i64 { match x { 1 => { g(1) }, 2 => { g(2); } } }",
        "fn f(x: i64) -> i64 { match x { 1 => { if x > 0 { 5 } else { 6 } } } }",
        "fn f(x: i64) -> i64 { match x { 1 => { match x { 1 => 10, _ => 0 } } } }",
    ] {
        refused(body);
    }
}

/// A guard on each arm: no arm is sure to run, whatever the type of the value.
#[test]
fn a_guard_on_each_arm_needs_an_open_arm() {
    for body in [
        "fn f(x: i64) -> i64 { match x { n if n > 0 => 10, n if n < 0 => 20 } }",
        "fn f(x: i64) -> i64 { let r = match x { _ if x > 0 => 10 }; r }",
        "enum C { A, B }\nfn f(c: C) -> i64 { match c { k if k == C::A => 1 } }",
    ] {
        let Err(found) = parse_with_diagnostics(&program(body)) else {
            panic!("accepted: {body}");
        };
        assert_eq!(found[0].code, CODE, "{body}: {}", found[0].message);
        assert!(found[0].message.contains("each arm has a guard"), "{body}");
        assert_eq!(found.len(), 1, "{body}");
    }
    accepted("fn f(x: i64) -> i64 { match x { n if n > 0 => 10, _ => 20 } }");
    accepted("fn f(x: i64) -> i64 { match x { n if n > 0 => g(1) } 0 }");
}

/// The rules for a string and for an enum keep their own message, one time.
#[test]
fn other_matches_are_not_judged_here() {
    accepted("fn f(s: String) -> i64 { match s { \"a\" => 1 } }");
    for body in [
        "enum C { A, B }\nfn f(c: C) -> i64 { let r = match c { C::A => 1 }; r }",
        "fn f(o: Option<i64>) -> i64 { let r = match o { Some(v) => v }; r }",
    ] {
        let Err(found) = parse_with_diagnostics(&program(body)) else {
            panic!("accepted: {body}");
        };
        assert!(!found[0].message.contains(NEEDLE), "{}", found[0].message);
        assert_eq!(found.len(), 1, "{body}");
    }
}

/// The accepted forms keep their value where the MLIR build runs.
#[test]
fn accepted_forms_keep_their_value() {
    let rows: [(&str, i32, &str); 4] = [
        (
            "wildcard",
            23,
            "fn f(x: i64) -> i64 { match x { 1 => 10, _ => 3 } }\nfn main() -> i64 { f(1) + f(7) + f(1) }",
        ),
        (
            "bool_both",
            12,
            "fn f(x: bool) -> i64 { match x { true => 10, false => 2 } }\nfn main() -> i64 { f(true) + f(false) }",
        ),
        (
            "statement",
            5,
            "fn main() -> i64 { let mut r = 5; match r { 1 => { r = 9; } } r }",
        ),
        (
            "last_form",
            0,
            "fn main() -> i64 { let k: i64 = 1; if k > 0 { match k { 1 => { print(k) }, 2 => { print(2) } } } return 0; }",
        ),
    ];
    for (case, value, body) in rows {
        let source = program(body);
        accepted(body);
        if let Some(status) = legs::mlir_exit("match_number_arms", case, &source) {
            assert_eq!(status, value, "{case}");
        }
    }
}
