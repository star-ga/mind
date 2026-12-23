// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! 777 programs with values computed by hand (`tests/fixtures/integer_value_table.tsv`, whose
//! head names the columns), in the MLIR executable and in `mindc test`. Each row gives its value
//! or is refused by name: no wrong value, no crash. A submodule of `int_types_table_run`.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::common::project_parity::{Outcome, build_outcome, can_build, eval_outcome};

const TABLE: &str = include_str!("../fixtures/integer_value_table.tsv");
const ROWS: usize = 777;
/// One test per part, so that each one is short on a slow host.
const PARTS: usize = 8;
/// The exit status of a trap.
const TRAP: i32 = 79;

struct Row<'a> {
    id: &'a str,
    /// The file name without `.mind`, and the source.
    files: Vec<(&'a str, &'a str)>,
    want: &'a str,
    /// The value of a program that the build may refuse too.
    open: Option<&'a str>,
    refuses: Vec<&'a str>,
}

fn rows() -> Vec<Row<'static>> {
    let lines = TABLE.lines().filter(|line| !line.starts_with('#')).skip(1);
    let row = |line: &'static str| {
        let cells: Vec<&str> = line.split('\t').collect();
        let [id, files, program, want, open, refuses] = cells[..] else {
            panic!("a row has six columns: {line}");
        };
        let names = files.split(',').map(|name| name.trim_end_matches(".mind"));
        let (kind, value) = open.split_once(':').unwrap_or((open, ""));
        Row {
            id,
            files: names.zip(program.split(" @@ ")).collect(),
            want,
            open: matches!(kind, "ruled" | "gap").then_some(value),
            refuses: refuses.split(',').collect(),
        }
    };
    lines.map(row).collect()
}

/// `main` as a function whose result `score` compares with the full 64 bits of `value`.
fn program(row: &Row, value: &str) -> String {
    let main = row.files.iter().find(|(name, _)| *name == "main");
    let main = main.expect("an entry").1;
    assert!(main.contains("fn main() -> i64"), "{}: an entry", row.id);
    let main = main.replace("fn main() -> i64", "fn table_value() -> i64");
    let value = match value.strip_prefix('-') {
        Some(digits) => format!("0 - {digits}"),
        None => value.to_string(),
    };
    format!(
        "{main}\nfn score() -> i64 {{ let got: i64 = table_value(); let want: i64 = {value}; \
         if got == want {{ return 1; }} return 0; }}"
    )
}

/// What is wrong with the `outcome` of `row` on `engine`; `None` for a good one.
fn fault(row: &Row, engine: &str, outcome: &Outcome) -> Option<String> {
    let wrong_program = row.want == "REFUSED";
    match outcome {
        Outcome::Score(_) if wrong_program && row.open.is_none() => {
            Some("a wrong program is accepted".to_string())
        }
        Outcome::Score(1) if row.want != "TRAP" => None,
        // The evaluator reports a trap as an error of the test.
        Outcome::Refused(_) if row.want == "TRAP" && engine == "test" => None,
        Outcome::Score(TRAP) if row.want == "TRAP" => None,
        Outcome::Refused(_) if wrong_program || row.refuses.contains(&engine) => None,
        Outcome::Refused(log) => Some(format!("a right program is refused\n{log}")),
        Outcome::Score(status) => Some(format!("a wrong value (status {status})")),
        Outcome::Crash(log) => Some(format!("a crash\n{log}")),
    }
}

fn part(at: usize) {
    let all = rows();
    assert_eq!(all.len(), ROWS, "the rows of the table");
    if !can_build() {
        return;
    }
    let chosen: Vec<&Row> = all.iter().skip(at).step_by(PARTS).collect();
    let next = AtomicUsize::new(0);
    let one = || {
        let mut faults = Vec::new();
        while let Some(row) = chosen.get(next.fetch_add(1, Ordering::Relaxed)) {
            let value = row.open.unwrap_or(match row.want {
                "REFUSED" | "TRAP" => "0",
                value => value,
            });
            let main = program(row, value);
            let others = row.files.iter().filter(|(name, _)| *name != "main");
            let modules: Vec<(&str, &str)> = others.copied().collect();
            let stem = format!("value_{}", row.id);
            for (engine, outcome) in [
                ("mlir", build_outcome(&stem, &main, &modules)),
                ("test", eval_outcome(&stem, &main, &modules)),
            ] {
                let found = fault(row, engine, &outcome);
                faults.extend(found.map(|text| format!("{} on {engine}: {text}", row.id)));
            }
        }
        faults
    };
    let faults: Vec<String> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..2).map(|_| scope.spawn(one)).collect();
        let done = workers.into_iter().map(|worker| worker.join());
        done.flat_map(|faults| faults.expect("a worker")).collect()
    });
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[test]
fn values_part_1() {
    part(0);
}

#[test]
fn values_part_2() {
    part(1);
}

#[test]
fn values_part_3() {
    part(2);
}

#[test]
fn values_part_4() {
    part(3);
}

#[test]
fn values_part_5() {
    part(4);
}

#[test]
fn values_part_6() {
    part(5);
}

#[test]
fn values_part_7() {
    part(6);
}

#[test]
fn values_part_8() {
    part(7);
}

/// The table can fail: another number, a lost refusal and a missing trap are each a fault.
#[test]
fn a_wrong_row_is_a_fault() {
    let all = rows();
    let row = all
        .iter()
        .find(|row| row.id == "lit-u8-div")
        .expect("a row");
    let outcome = build_outcome("value_control", &program(row, "133"), &[]);
    assert!(fault(row, "mlir", &outcome).is_some(), "a wrong value");
    let refused = Outcome::Refused(String::new());
    assert!(fault(row, "mlir", &refused).is_some(), "a refusal");
    let wrong = |row: &&Row| row.want == "REFUSED" && row.open.is_none();
    let wrong = all.iter().find(wrong).expect("a row");
    let accepted = fault(wrong, "mlir", &Outcome::Score(1));
    assert!(accepted.is_some(), "an accepted wrong program");
    let trap = all.iter().find(|row| row.want == "TRAP").expect("a row");
    assert!(fault(trap, "mlir", &Outcome::Score(1)).is_some(), "no trap");
}
