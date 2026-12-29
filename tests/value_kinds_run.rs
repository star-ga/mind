// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value keeps its kind and its type: a number is no address, an operator gives the type of its
//! operands, and a value that nobody wrote is refused.
//!
//! `fixtures/value_kinds/programs.tsv` has one program on a line: the rule, a name, what is wanted
//! and the source, with `\n` for a line end. What is wanted: `refused CODE` (the check and both
//! back ends), `unbuilt CODE` (both back ends), `warned CODE` (the check takes it with that warning),
//! `runs OUTPUT` or `exits STATUS`. The native back
//! end may refuse a program that runs, and names the form then. Each rule has programs that are
//! refused or gave another value, and valid ones beside them that stay.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test value_kinds_run`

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

const PROGRAMS: &str = include_str!("fixtures/value_kinds/programs.tsv");

/// The status of a program that the native back end does not take: it names the form.
const NATIVE_REFUSES: i32 = 3;

/// What a stage of the tool chain says about a program that it cannot take.
const RAW: [&str; 4] = [
    "mlir-opt failed",
    "mlir-translate failed",
    "undefined reference",
    "panicked at",
];

struct Row {
    rule: &'static str,
    name: &'static str,
    kind: &'static str,
    want: &'static str,
    source: String,
}

fn rows() -> Vec<Row> {
    let lines = PROGRAMS.lines().filter(|line| !line.starts_with('#'));
    let row = |line: &'static str| {
        let parts: Vec<&str> = line.split('\t').collect();
        let [rule, name, wanted, source] = parts[..] else {
            panic!("a line has four columns: {line}");
        };
        let (kind, want) = wanted.split_once(' ').expect("a kind and a value");
        let source = source.replace("\\n", "\n");
        Row {
            rule,
            name,
            kind,
            want,
            source,
        }
    };
    lines.map(row).collect()
}

fn text(out: &Output) -> String {
    let (stdout, stderr) = (&out.stdout, &out.stderr);
    String::from_utf8_lossy(stdout).into_owned() + &String::from_utf8_lossy(stderr)
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(require_mindc());
    let run = command.args(args).current_dir(dir).output();
    run.expect("spawn mindc")
}

/// What is wrong with the refusal of `row`, on the check and on each back end.
fn refusal(row: &Row, dir: &Path) -> Option<String> {
    let out = mindc(dir, &["check", "--no-fmt", "main.mind"]);
    let log = text(&out);
    if row.kind == "refused" && (out.status.code() != Some(1) || !log.contains(row.want)) {
        return Some(format!("check: {}\n{log}", out.status));
    }
    for backend in ["mlir", "native"] {
        let out = mindc(
            dir,
            &["build", "--backend", backend, "--out=out", "main.mind"],
        );
        let log = text(&out);
        let refused = matches!(out.status.code(), Some(1 | NATIVE_REFUSES));
        let named = backend == "native" || log.contains(row.want);
        let raw = RAW.iter().any(|raw| log.contains(raw));
        if !refused || !named || raw || dir.join("out").exists() {
            return Some(format!("{backend}: {}\n{log}", out.status));
        }
    }
    None
}

/// What is wrong with the warning of `row`.
fn warning(row: &Row, dir: &Path) -> Option<String> {
    let out = mindc(dir, &["check", "--no-fmt", "main.mind"]);
    let log = text(&out);
    let warned = out.status.success() && log.contains(row.want);
    (!warned).then(|| format!("check: {}\n{log}", out.status))
}

/// What is wrong with the run of `row` on each back end.
fn run(row: &Row, dir: &Path) -> Option<String> {
    for backend in ["mlir", "native"] {
        let out = mindc(
            dir,
            &["build", "--backend", backend, "--out=out", "main.mind"],
        );
        let log = text(&out);
        if backend == "native" && !out.status.success() {
            let named = log.contains("lane.") || log.contains("lower.") || log.contains("native.");
            if out.status.code() == Some(NATIVE_REFUSES) || named {
                continue;
            }
            return Some(format!("native: {}\n{log}", out.status));
        }
        if !gate::compiled(&format!("value_kinds::{}", row.name), &out) {
            continue;
        }
        if !out.status.success() {
            return Some(format!("{backend}: {}\n{log}", out.status));
        }
        let ran = Command::new(dir.join("out")).output().expect("run");
        std::fs::remove_file(dir.join("out")).expect("remove the program");
        let shown = String::from_utf8_lossy(&ran.stdout);
        let shown = shown.split_whitespace().collect::<Vec<_>>().join(" ");
        let status = ran.status.code().map(|code| code.to_string());
        let right = match row.kind {
            "exits" => status.as_deref() == Some(row.want),
            _ => shown == row.want && ran.status.success(),
        };
        if !right {
            return Some(format!("{backend}: {} with `{shown}`", ran.status));
        }
    }
    None
}

/// Each program of the rules `rules` does what its line says.
fn holds(rules: &[&str]) {
    let rows: Vec<Row> = rows()
        .into_iter()
        .filter(|row| rules.contains(&row.rule))
        .collect();
    for rule in rules {
        let of = |wanted: &[&str]| {
            let mut own = rows.iter().filter(|row| row.rule == *rule);
            own.any(|row| wanted.contains(&row.kind))
        };
        assert!(of(&["runs", "exits"]), "`{rule}` has no valid program");
    }
    let faults = rows.iter().filter_map(|row| {
        let dir = scratch_dir("value_kinds").join(row.name);
        std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
        std::fs::write(dir.join("main.mind"), &row.source).expect("write source");
        let fault = match row.kind {
            "refused" | "unbuilt" => refusal(row, &dir),
            "warned" => warning(row, &dir),
            "runs" | "exits" => run(row, &dir),
            kind => panic!("{}: what is `{kind}`?", row.name),
        };
        fault.map(|fault| format!("{} wants {} {}\n{fault}", row.name, row.kind, row.want))
    });
    let faults: Vec<String> = faults.collect();
    assert!(faults.is_empty(), "{}", faults.join("\n----\n"));
}

/// Mutant: `&`, `|` and `^` of two small types give a value of that type before release 0.11.
#[test]
fn a_bit_operator_on_small_types_gives_no_width() {
    holds(&["bits"]);
}

/// Mutant: a place of a number type takes each value that runs as an address.
#[test]
fn a_text_is_no_number() {
    holds(&["text_as_number"]);
}

/// Mutant: a place of a type that runs as an address takes each number.
#[test]
fn a_number_is_no_address() {
    holds(&["number_as_address"]);
}

/// Mutant: each element keeps its type before release 0.11, or a `u64` one does not.
#[test]
fn a_library_read_gives_an_i64_or_a_u64() {
    holds(&["library_read"]);
}

/// Mutant: a number above `i64::MAX` in a list without a type makes it a list of `u64`.
#[test]
fn a_list_without_a_type_is_a_list_of_i64() {
    holds(&["list_of_u64"]);
}

/// Mutant: the parts of a value that goes into a place as a whole are not compared.
#[test]
fn the_parts_of_a_value_fit_the_parts_of_its_place() {
    holds(&["parts"]);
}

/// Mutant: a parameter `&Option<T>` is no `Option`.
#[test]
fn an_option_without_a_payload_type_gives_the_type_of_the_default() {
    holds(&["payload"]);
}

/// Mutant: a parameter `&f64` has the type of an address.
#[test]
fn a_borrowed_float_is_that_float() {
    holds(&["lent_float"]);
}

/// Mutant: the 32 bits of a method result are not widened beside 64 bits.
#[test]
fn a_method_result_beside_a_wider_number_is_widened() {
    holds(&["method_result"]);
}

/// Mutant: a table of `-0.0` goes to the tools as a constant.
#[test]
fn a_table_of_negative_zeros_keeps_the_sign() {
    holds(&["negative_zero"]);
}

/// Mutant: `main` without a result gives the value of its last statement.
#[test]
fn a_main_without_a_result_exits_with_0() {
    holds(&["unit_main"]);
}

/// Mutant: an operator on `bytes` is taken.
#[test]
fn an_operator_takes_no_bytes() {
    holds(&["bytes"]);
}

/// Mutant: a list, a map or a set goes into a place of a number.
#[test]
fn a_list_is_no_number() {
    holds(&["list_as_number"]);
}

/// Mutant: the path of a variant with parts is a value.
#[test]
fn a_variant_with_parts_names_them() {
    holds(&["variant_parts"]);
}

/// Mutant: a call of a function that changes its parameter is not looked at.
#[test]
fn a_change_of_a_lent_number_is_taken_at_the_call() {
    holds(&["lent_parameter"]);
}
