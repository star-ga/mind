// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Value numbers restart in each function, and a generic function is in the body only as its
//! instances: the evidence of a program says so for each order of its functions. The programs
//! stand in `tests/fixtures/evidence_scopes.tsv`; each is sealed, verified, built and run.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test evidence_scopes_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir};
use std::path::Path;
use std::process::{Command, Output};

const TABLE: &str = include_str!("fixtures/evidence_scopes.tsv");

fn text(out: &Output) -> String {
    String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned()
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(require_mindc());
    command.args(args).current_dir(dir);
    command.output().expect("spawn mindc")
}

/// What is wrong with the row, if anything is.
fn fault(name: &str, want: &str, program: &str) -> Option<String> {
    let dir = scratch_dir("evidence_scopes").join(name);
    std::fs::create_dir_all(&dir).expect("folder");
    std::fs::write(dir.join("main.mind"), program).expect("source");
    let (mode, prints) = want.split_once(' ').expect("a mode and a number");
    let sealed = mindc(&dir, &["main.mind", "--emit-evidence", "a.mic3"]);
    if !sealed.status.success() {
        return Some(format!("{name}: no evidence\n{}", text(&sealed)));
    }
    let verified = mindc(&dir, &["verify", "a.mic3"]);
    let said = text(&verified);
    let found = said.lines().find_map(|line| line.strip_prefix("fp_mode:"));
    if !verified.status.success() || found.map(str::trim) != Some(mode) {
        return Some(format!("{name}: want {mode}\n{said}"));
    }
    let strict = mindc(&dir, &["verify", "--require-strict-fp", "a.mic3"]);
    if strict.status.success() != (mode == "strict") {
        return Some(format!("{name}: --require-strict-fp\n{}", text(&strict)));
    }
    let args = ["build", "--backend", "mlir", "--out=a.out", "main.mind"];
    let built = mindc(&dir, &args);
    if !gate::compiled(&format!("evidence_scopes::{name}"), &built) {
        return None;
    }
    let ran = Command::new(dir.join("a.out")).output().expect("run");
    let shown = text(&ran).trim().to_string();
    (shown != prints).then(|| format!("{name}: prints {shown}, not {prints}"))
}

fn assert_rule(rule: &str) {
    let rows = TABLE
        .lines()
        .map(|line| line.split('\t').collect::<Vec<_>>());
    let rows: Vec<_> = rows.filter(|row| row[0] == rule).collect();
    assert!(rows.len() > 3, "{rule} has {} rows", rows.len());
    let faults = rows.iter().filter_map(|row| {
        assert_eq!(row.len(), 4, "a row of {rule} has four parts");
        fault(row[1], row[2], &row[3].replace("\\n", "\n"))
    });
    let faults: Vec<String> = faults.collect();
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[test]
fn scope_of_the_strict_scan() {
    assert_rule("scope_of_the_strict_scan");
}

#[test]
fn receipt_of_a_generic_loop() {
    assert_rule("receipt_of_a_generic_loop");
}
