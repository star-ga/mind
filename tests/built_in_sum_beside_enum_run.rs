// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare `Some(..)`, `Ok(..)` or `Err(..)` in a file where an enum has a variant of that name.
//!
//! At a place with the written type `Option<T>` or `Result<T, E>` the call builds that value.
//! Where no written type says it, or the type is the other enum, the call is refused.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test built_in_sum_beside_enum_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{legs, project_parity};

const T: &str = "built_in_sum_beside_enum_run";

const ITEMS: &str = "enum Level { Info, Err }
enum Part { Some(i64), Ok(i64), Other }
struct Held { r: Result<i64, i64>, o: Option<i64> }
fn f(x: i64) -> Result<i64, i64> { if x > 0 { return Ok(x); } return Err(0 - x); }
fn tail(x: i64) -> Result<i64, i64> { if x > 0 { Ok(x) } else { Err(0 - x) } }
fn arm(x: i64) -> Option<i64> { match x { 0 => None, n => Some(n + 1) } }
fn nested(x: i64) -> Result<Option<i64>, i64> { return Ok(Some(x)); }
fn read(r: Result<i64, i64>) -> i64 { return match r { Ok(v) => v + 100, Err(e) => e }; }
fn open(o: Option<i64>) -> i64 { return match o { Some(v) => v, None => 50 }; }
";

/// The body of `main` and its value.
const VALUES: &[(&str, i32)] = &[
    ("return read(f(0 - 7));", 7),
    ("return read(f(3));", 103),
    ("return read(tail(0 - 7)) + read(tail(1));", 108),
    ("return open(arm(0)) + open(arm(4));", 55),
    (
        "return match nested(6) { Ok(o) => open(o), Err(e) => e };",
        6,
    ),
    ("return read(Err(9));", 9),
    ("let r: Result<i64, i64> = Err(8); return read(r);", 8),
    (
        "let h = Held { r: Ok(2), o: Some(3) }; return read(h.r) + open(h.o);",
        105,
    ),
    // The own variants keep their meaning where the enum is written.
    (
        "let p = Part::Some(4); return match p { Part::Some(v) => v, _ => 0 };",
        4,
    ),
    (
        "return match Level::Err { Level::Err => 6, Level::Info => 1 };",
        6,
    ),
];

/// Bodies where nothing written says which enum the call means.
const REFUSED: &[&str] = &[
    "let r = Err(3); return 0;",
    "let p: Part = Some(5); return 0;",
    "let v = Ok(1); return match v { Part::Ok(n) => n, _ => 0 };",
];

fn program(body: &str) -> String {
    format!("{ITEMS}fn main() -> i64 {{ {body} }}\n")
}

#[test]
fn the_written_type_of_the_place_decides() {
    let mut wrong = Vec::new();
    for (i, (body, want)) in VALUES.iter().enumerate() {
        match legs::mlir_exit(T, &format!("value_{i}"), &program(body)) {
            Some(status) if status != *want => wrong.push(format!("{body}: {status}, not {want}")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_test_run_gives_the_same_values() {
    let mut tests = String::new();
    for (i, (body, want)) in VALUES.iter().enumerate() {
        tests += &format!("fn row{i}() -> i64 {{ {body} }}\n");
        tests += &format!("#[test]\nfn t{i}() {{ assert row{i}() == {want}; }}\n");
    }
    let (rc, out) = legs::eval_test(T, "evaluator", &format!("{ITEMS}{tests}"));
    assert_eq!(rc, 0, "{out}");
    let passed = format!("{} passed; 0 failed", VALUES.len());
    assert!(out.contains(&passed), "{out}");
}

#[test]
fn a_place_without_a_written_type_is_refused() {
    let (rc, out) = legs::check(T, "accepted", &program(VALUES[0].0));
    assert_eq!(rc, 0, "{out}");
    for (i, body) in REFUSED.iter().enumerate() {
        let (rc, out) = legs::check(T, &format!("refused_{i}"), &program(body));
        assert_eq!(rc, 1, "{body}: {out}");
        assert!(out.contains("ambiguous bare enum variant"), "{body}: {out}");
        assert!(out.contains("E2002"), "{body}: {out}");
    }
}

#[test]
fn an_enum_of_an_imported_module_changes_nothing() {
    let main = "import levels;
fn f(x: i64) -> Result<i64, i64> { if x > 0 { return Ok(x); } return Err(0 - x); }
fn score() -> i64 { return match f(0 - 7) { Ok(v) => v + 100, Err(e) => e }; }";
    let levels = "pub enum Level { Info, Err }\npub fn unused() -> i64 { return 0; }\n";
    project_parity::assert_both(T, main, &[("levels", levels)], 7);
}
