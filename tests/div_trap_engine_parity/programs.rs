// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The program of a set of rows, and the rows that two engines refuse until the next release.

use super::*;

/// The number of rows that wait.
pub(super) const WAITING: usize = 6;

/// An `i32` function whose value goes to a `let q: i32`: `--emit-shared` and `mind eval` refuse
/// it with E2004. The executable and `mindc test` run these rows.
pub(super) fn waits(row: &Row) -> bool {
    row.name.starts_with("i32 ") && row.name.ends_with(", parameter")
}

pub(super) fn sources(rows: &[Row]) -> String {
    rows.iter().map(|row| row.source.as_str()).collect()
}

/// Every row, `row(at, k)`, and a `main` that prints the rows that have a value when it has no
/// argument, or runs the row whose number is the count of its arguments, less one. `k` is the
/// null at the end of `argv`.
#[cfg(feature = "cross-module-imports")]
pub(super) fn program(rows: &[Row]) -> String {
    program_of(rows, &(0..rows.len()).collect::<Vec<usize>>())
}

/// [`program`] of the rows `numbers` alone: `row(at, k)` runs the row at place `at` of them.
pub(super) fn program_of(rows: &[Row], numbers: &[usize]) -> String {
    let mut text: String = numbers.iter().map(|&n| rows[n].source.as_str()).collect();
    let mut calls = String::new();
    let mut prints = String::new();
    for (at, &number) in numbers.iter().enumerate() {
        calls += &format!("    if at == {at} {{ return r{number}(k); }}\n");
        if rows[number].want != Out::Trap {
            prints += &format!("    print(r{number}(k));\n");
        }
    }
    text += &format!("pub fn row(at: i64, k: i64) -> i64 {{\n{calls}    return 0;\n}}\n");
    text += &format!(
        "fn main(argc: i64, argv: i64) -> i64 {{\n    let k: i64 = __mind_load_i64(argv + 8 * argc);\n    \
         if argc > 1 {{ print(row(argc - 2, k)); return 0; }}\n{prints}    return 0;\n}}\n"
    );
    text
}

/// The shared library build refuses each row of `waiting`, one E2004 for each. Red when one of
/// them starts to build.
pub(super) fn assert_library_refuses(rows: &[Row], waiting: &[usize]) {
    let text = program_of(rows, waiting);
    let text = &text[..text.find("fn main(").expect("an entry")];
    let main = write_program("edges_so_waits", text);
    let library = main.with_file_name("p.so");
    let _ = fs::remove_file(&library);
    let built = Command::new(common::require_mindc())
        .arg(&main)
        .arg("--emit-shared")
        .arg(&library)
        .output()
        .expect("spawn mindc");
    let faults = String::from_utf8_lossy(&built.stderr).to_string();
    assert!(!built.status.success(), "the form builds now:\n{faults}");
    let refused = faults.matches("error[type-check][E2004]").count();
    assert_eq!(refused, waiting.len(), "{faults}");
}

/// `mind eval` refuses each waiting row with E2004 and prints no value. The count of them.
pub(super) fn assert_eval_refuses(rows: &[Row]) -> usize {
    let mut refused = 0;
    for (at, row) in rows.iter().enumerate().filter(|(_, row)| waits(row)) {
        let ran = Command::new(common::mind_bin())
            .args(["eval", &format!("{}r{at}(0)", row.source)])
            .output()
            .expect("spawn mind eval");
        let shown = String::from_utf8_lossy(&ran.stdout).to_string();
        let said = format!("{shown}{}", String::from_utf8_lossy(&ran.stderr));
        let value = shown
            .lines()
            .next()
            .is_some_and(|l| l.parse::<i64>().is_ok());
        assert!(!value && said.contains("E2004"), "{}: {said}", row.name);
        refused += 1;
    }
    refused
}
