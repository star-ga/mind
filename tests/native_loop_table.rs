// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Starts the tests of the loop table (docs/native-loop-table.md). They are written in MIND:
//! tests/native_loop_table is a program that takes the parser and the nb_loop_* parts of
//! examples/mindc_mind, fills the table of a source and compares its text. This file builds it in
//! a folder of its own and hands it the files. The table is no part of the compiler yet.
#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "mlir-build",
    feature = "cross-module-imports"
))]

mod common;

use common::{gate, mindc_bin};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn root(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn text(path: &str) -> String {
    fs::read_to_string(root(path)).expect(path)
}

fn sources(folder: &str) -> Vec<PathBuf> {
    let entries = fs::read_dir(root(folder)).expect(folder);
    let mut files: Vec<_> = entries.map(|e| e.expect("an entry").path()).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "mind"));
    files.sort();
    files
}

/// The test program with one text of one part changed, in `dir`. None: this host has no back end.
fn build(dir: &Path, change: Option<[&str; 3]>) -> Option<PathBuf> {
    let part = |p: &Path| {
        let name = p.file_name().unwrap().to_string_lossy();
        ["nb_", "nbt_", "nbx_", "tc_"]
            .iter()
            .any(|s| name.starts_with(s))
    };
    let parts = sources("examples/mindc_mind")
        .into_iter()
        .filter(|p| part(p));
    for file in parts.chain(sources("tests/native_loop_table")) {
        fs::copy(&file, dir.join(file.file_name().unwrap())).expect("copy a part");
    }
    let project = root("tests/native_loop_table/Mind.toml");
    fs::copy(project, dir.join("Mind.toml")).expect("copy the project");
    if let Some([file, from, to]) = change {
        let old = fs::read_to_string(dir.join(file)).expect(file);
        assert_eq!(old.matches(from).count(), 1, "{file}: {from}");
        fs::write(dir.join(file), old.replace(from, to)).expect("write the change");
    }
    let mut mindc = Command::new(mindc_bin());
    mindc.args(["build", "--backend", "mlir", "--release", "--no-cache"]);
    mindc
        .args(["--emit=binary", "--out=loop_table"])
        .current_dir(dir);
    let out = mindc.output().expect("start mindc");
    gate::compiled("native_loop_table", &out).then(|| dir.join("loop_table"))
}

fn run(image: &Path, command: &str, input: &Path) -> Output {
    let mut table = Command::new(image);
    table
        .arg(command)
        .stdin(Stdio::from(fs::File::open(input).expect("open the input")));
    table.output().expect("start the test program")
}

fn good(image: &Path, command: &str, input: &Path) {
    let out = run(image, command, input);
    let said = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{command}: {said}");
}

/// One file with the programs of the rules, their table and the list of what fires.
fn bundle(dir: &Path) -> PathBuf {
    let mut all = String::new();
    for (mark, folder) in [
        ("right", "tests/loop_rules/right"),
        ("in_place", "tests/native_loop_table/in_place"),
    ] {
        for file in sources(folder) {
            let name = file.file_stem().unwrap().to_string_lossy();
            // deferred: the table should know the trap that the parser makes of `assert(false)`,
            // stubbed because it is compiler text. Upgrade path: nlc_is_stop in nb_loop_stop.mind.
            let program = fs::read_to_string(&file).unwrap();
            let program = program.replace("assert(false)", "__mind_sys_exit_group(77)");
            all += &format!("=== {mark}/{name}\n{program}");
        }
    }
    all += &format!("=== decisions\n{}", text("tests/loop_rules/decisions.tsv"));
    all += &format!(
        "=== changed\n{}",
        text("tests/native_loop_table/changed.tsv")
    );
    all += &format!("=== fires\n{}", text("tests/native_loop_table/fires.tsv"));
    let path = dir.join("bundle");
    fs::write(&path, all).expect("write the bundle");
    path
}

#[test]
fn the_table_says_what_its_tests_say() {
    let dir = tempfile::tempdir().expect("a folder");
    let Some(image) = build(dir.path(), None) else {
        return;
    };
    let cases = root("tests/native_loop_table/cases.txt");
    good(&image, "cases", &cases);
    good(&image, "table", &bundle(dir.path()));
    good(&image, "many", &cases);
}

/// Each row of mutants.tsv changes one part. The cases must then give another text.
#[test]
#[ignore = "builds the test program once for each mutant, about a minute each"]
fn each_mutant_is_seen() {
    let table = text("tests/native_loop_table/mutants.tsv");
    for line in table.lines().skip(1) {
        let cells: Vec<_> = line.split('\t').map(|c| c.replace("\\n", "\n")).collect();
        let dir = tempfile::tempdir().expect("a folder");
        let Some(image) = build(dir.path(), Some([&cells[1], &cells[2], &cells[3]])) else {
            return;
        };
        let cases = root("tests/native_loop_table/cases.txt");
        let out = run(&image, "cases", &cases);
        assert_eq!(out.status.code(), Some(1), "{}: nothing is red", cells[0]);
    }
}
