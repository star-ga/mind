// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `main` without a result type ends with the status 0. Where a way through its body ends in a
//! number or a `bool`, that value is lost, and the warning `value_change` says it at the value:
//! the check, each back end that builds the program, and `mindc test`. A `;` behind the value, a
//! call that gives nothing, `print(..)` and a `main` with a result type have no such warning.
//!
//! `fixtures/main_status.tsv` has one program on a line: a name, the number of warnings, the
//! status of the program and the source, with `\n` for a line end. A line `--- lib` in the source
//! starts the file `lib.mind`.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test main_status_warning_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir};

use std::path::Path;
use std::process::{Command, Output};

const PROGRAMS: &str = include_str!("fixtures/main_status.tsv");
const WARNING: &str = "value_change";
const REPAIR: &str = "write `fn main() -> i64`";
const MANIFEST: &str =
    "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";

struct Row {
    name: &'static str,
    warnings: usize,
    status: i32,
    source: String,
}

fn rows() -> Vec<Row> {
    let lines = PROGRAMS.lines().filter(|line| !line.starts_with('#'));
    let row = |line: &'static str| {
        let parts: Vec<&str> = line.split('\t').collect();
        let [name, warnings, status, source] = parts[..] else {
            panic!("a line has four columns: {line}");
        };
        Row {
            name,
            warnings: warnings.parse().expect("a number of warnings"),
            status: status.parse().expect("a status"),
            source: source.replace("\\n", "\n"),
        }
    };
    lines.map(row).collect()
}

fn mindc(dir: &Path, args: &[&str]) -> (Output, String) {
    let mut command = Command::new(require_mindc());
    let out = command.args(args).current_dir(dir).output();
    let out = out.expect("spawn mindc");
    let text = [&out.stdout[..], &out.stderr[..]].concat();
    (out, String::from_utf8_lossy(&text).into_owned())
}

/// What is wrong with the warnings in `log`, the output of the command `by`.
fn told(row: &Row, by: &str, log: &str) -> Option<String> {
    let (found, repairs) = (log.matches(WARNING).count(), log.matches(REPAIR).count());
    let right = found == row.warnings && repairs == row.warnings;
    (!right).then(|| {
        let want = row.warnings;
        format!(
            "{} by {by}: {found} warnings, {repairs} repairs, want {want}\n{log}",
            row.name
        )
    })
}

/// What is wrong with `row`: the check, then each back end with a run, then `mindc test`.
fn fault(row: &Row) -> Option<String> {
    let dir = scratch_dir("main_status").join(row.name);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let mut files = row.source.split("--- ");
    let main = files.next().unwrap_or_default();
    std::fs::write(dir.join("main.mind"), main).expect("write source");
    for (name, text) in files.filter_map(|file| file.split_once('\n')) {
        std::fs::write(dir.join("Mind.toml"), MANIFEST).expect("write the manifest");
        std::fs::write(dir.join(format!("{name}.mind")), text).expect("write the other file");
    }
    let (out, log) = mindc(&dir, &["check", "--no-fmt", "main.mind"]);
    if !out.status.success() {
        return Some(format!(
            "{}: the check gives {}\n{log}",
            row.name, out.status
        ));
    }
    if let Some(fault) = told(row, "check", &log) {
        return Some(fault);
    }
    for backend in ["mlir", "native"] {
        let args = ["build", "--backend", backend, "--out=out", "main.mind"];
        let (out, log) = mindc(&dir, &args);
        // The native back end names a form that it does not take.
        if backend == "native" && !out.status.success() && log.contains("error[backend-native]") {
            continue;
        }
        if !gate::compiled(&format!("main_status::{}", row.name), &out) {
            continue;
        }
        if let Some(fault) = told(row, backend, &log) {
            return Some(fault);
        }
        let ran = Command::new(dir.join("out")).status().expect("run");
        std::fs::remove_file(dir.join("out")).expect("remove the program");
        if ran.code() != Some(row.status) {
            return Some(format!("{} by {backend}: {ran}", row.name));
        }
    }
    let source = format!("{}#[test]\nfn holds() {{ assert(1 == 1); }}\n", main);
    std::fs::write(dir.join("main.mind"), source).expect("write source");
    let (_, log) = mindc(&dir, &["test", "main.mind"]);
    told(row, "test", &log)
}

/// Mutants: the end of a way is not looked at; a `;` in front of the brace is not seen.
#[test]
fn a_number_that_ends_a_main_without_a_result_is_told_as_lost() {
    let rows = rows();
    let told = rows.iter().filter(|row| row.warnings > 0).count();
    assert!(told > 0 && told < rows.len(), "both kinds of rows");
    let faults: Vec<String> = std::thread::scope(|scope| {
        let of = |part: &[Row]| part.iter().filter_map(fault).collect::<Vec<_>>();
        let parts = rows.chunks(rows.len().div_ceil(6));
        let runs: Vec<_> = parts.map(|part| scope.spawn(move || of(part))).collect();
        let found = runs.into_iter().map(|run| run.join().expect("a row"));
        found.flatten().collect()
    });
    assert!(faults.is_empty(), "{}", faults.join("\n----\n"));
}
