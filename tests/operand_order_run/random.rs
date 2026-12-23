// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Random programs against the values of a reference interpreter
//! (`tests/fixtures/scope_programs.tsv`), in the MLIR executable and in `mindc test`. Many
//! bodies share one program, so the 200 rows stay fast. A submodule of `operand_order_run`.

use crate::common::project_parity::{Modules, Outcome, build_outcome, can_build, eval_outcome};

const TABLE: &str = include_str!("../fixtures/scope_programs.tsv");
const HELPERS: &str = "fn g2(x: i64, y: i64) -> i64 { return x * 10 + y; }\n\
                       fn h8(x: u8) -> u8 { return x + 100; }\n";
const M1: &str = "pub const K: u8 = 200;\npub const G: i64 = 41;\n\
                  pub const H: u64 = 18446744073709551610;\n\
                  pub fn f(x: i64) -> i64 { return x + G; }\n";

fn literal(value: &str) -> String {
    match value.strip_prefix('-') {
        Some("9223372036854775808") => "0 - 9223372036854775807 - 1".to_string(),
        Some(digits) => format!("0 - {digits}"),
        None => value.to_string(),
    }
}

/// The rows whose id starts with `kind`: `(id, body, value)`.
fn rows(kind: char) -> Vec<Vec<&'static str>> {
    let lines = TABLE.lines().filter(|line| line.starts_with(kind));
    lines.map(|line| line.split('\t').collect()).collect()
}

/// `score()` is 1 when each body gives its value, else 2 and the place of the first wrong one.
fn program(rows: &[Vec<&str>]) -> String {
    let mut main = HELPERS.to_string();
    let mut score = String::new();
    for (at, row) in rows.iter().enumerate() {
        main += &format!("fn row_{at}() -> i64 {{ {} }}\n", row[1]);
        let (value, place) = (literal(row[2]), at + 2);
        score += &format!("if row_{at}() != {value} {{ return {place}; }} ");
    }
    main + &format!("fn score() -> i64 {{ {score}return 1; }}")
}

fn check(name: &str, rows: &[Vec<&str>], modules: Modules) {
    let main = program(rows);
    for (engine, outcome) in [
        ("mlir", build_outcome(name, &main, modules)),
        ("test", eval_outcome(name, &main, modules)),
    ] {
        let fault = match outcome {
            Outcome::Score(1) => continue,
            // The executable names the row; `mindc test` only tells that one is wrong.
            Outcome::Score(place) if place > 1 => rows[place as usize - 2].join("\t"),
            Outcome::Score(_) => "a wrong value".to_string(),
            Outcome::Refused(log) | Outcome::Crash(log) => log,
        };
        panic!("{name} on {engine}: {fault}");
    }
}

#[test]
fn random_bodies_give_the_values_of_the_reference() {
    let rows = rows('g');
    assert_eq!(rows.len(), 140, "the rows of one module");
    if can_build() {
        for (at, part) in rows.chunks(35).enumerate() {
            check(&format!("random_{at}"), part, &[]);
        }
    }
}

#[test]
fn random_bodies_with_a_module_give_the_values_of_the_reference() {
    let rows = rows('m');
    assert_eq!(rows.len(), 60, "the rows of two modules");
    if can_build() {
        let main = |part| format!("import m1;\n{}", program(part));
        for (at, part) in rows.chunks(30).enumerate() {
            let name = format!("random_module_{at}");
            let outcome = build_outcome(&name, &main(part), &[("m1", M1)]);
            assert!(matches!(outcome, Outcome::Score(1)), "{name} on mlir");
            let outcome = eval_outcome(&name, &main(part), &[("m1", M1)]);
            assert!(matches!(outcome, Outcome::Score(1)), "{name} on mindc test");
        }
    }
}

/// The test can fail: a wrong value of the last row is seen.
#[test]
fn a_wrong_value_is_seen() {
    let mut rows = rows('g');
    rows.truncate(3);
    rows[2][2] = "-9223372036854775808";
    if can_build() {
        let outcome = build_outcome("random_control", &program(&rows), &[]);
        assert!(matches!(outcome, Outcome::Score(4)), "the place of the row");
    }
}
