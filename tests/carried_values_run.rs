// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a loop, a branch, a jump and a match hand on: the value and its type, or a refusal by
//! name. The programs and their answers stand in three tables of `tests/fixtures`. The build
//! with MLIR gives each answer. The native back end gives it too, or refuses the program by name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test carried_values_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir};
use std::path::Path;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const TABLES: [&str; 3] = [
    include_str!("fixtures/carried_values.tsv"),
    include_str!("fixtures/carried_numbers.tsv"),
    include_str!("fixtures/carried_types.tsv"),
];

/// How many rows of one rule run at one time.
const WORKERS: usize = 6;

/// The manifest of a row with several files.
const MANIFEST: &str =
    "[package]\nname = \"carried\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";

fn text(out: &Output) -> String {
    String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned()
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(require_mindc());
    command.args(args).current_dir(dir);
    command.output().expect("spawn mindc")
}

/// What the image prints, its numbers side by side. A loop that never ends is stopped.
fn printed(image: &Path) -> String {
    let mut limited = Command::new("timeout");
    let out = limited.arg("120").arg(image).output().expect("run");
    let shown = String::from_utf8_lossy(&out.stdout);
    let shown = shown.split_whitespace().collect::<Vec<_>>().join(" ");
    match out.status.code() {
        Some(0) => shown,
        other => format!("{shown} and the status {other:?}"),
    }
}

/// What is wrong with the row, if anything is. `row` is its column `want`.
fn fault(name: &str, row: &str, program: &str) -> Option<String> {
    let dir = scratch_dir("carried_values").join(name);
    std::fs::create_dir_all(&dir).expect("folder");
    let mut files = program.split("\n--- ");
    let main = files.next().unwrap_or_default();
    std::fs::write(dir.join("main.mind"), main).expect("source");
    let mut project = false;
    for file in files {
        let (name, text) = file.split_once('\n').expect("a name and a text");
        std::fs::write(dir.join(name), text).expect("source");
        project = true;
    }
    if project {
        std::fs::write(dir.join("Mind.toml"), MANIFEST).expect("manifest");
    }
    // `narrowing: 5` builds with that warning and prints 5, `!narrowing: 5` without it.
    let (warning, want) = row.split_once(": ").unzip();
    let want = want.unwrap_or(row);
    let refused = want.starts_with('E') || want.contains("::");
    let target: &[&str] = if project { &[] } else { &["main.mind"] };
    let check = mindc(&dir, &[&["check", "--no-fmt"], target].concat());
    let log = text(&check);
    let named = log.contains("error") && log.contains(want);
    if refused != !check.status.success() || (refused && !named) {
        return Some(format!("{name}: check gives\n{log}"));
    }
    if let Some(code) = warning {
        let none = code.strip_prefix('!');
        if log.contains(&format!("::{}]", none.unwrap_or(code))) != none.is_none() {
            return Some(format!("{name}: check must give {code}\n{log}"));
        }
    }
    for backend in ["mlir", "native"] {
        let image = dir.join(format!("{backend}.out"));
        let _ = std::fs::remove_file(&image);
        let to = format!("--out={}", image.display());
        let out = mindc(
            &dir,
            &[&["build", "--backend", backend, &to], target].concat(),
        );
        let log = text(&out);
        if log.contains("panicked") {
            return Some(format!("{name}: {backend} panicked\n{log}"));
        }
        // The native back end names the form that it does not build, or the code.
        let by_name = backend == "native" && log.contains("error[backend-native]");
        if refused {
            let named = by_name || log.contains(want);
            if out.status.success() || image.exists() || !named {
                return Some(format!("{name}: {backend} must refuse with {want}\n{log}"));
            }
            continue;
        }
        if !out.status.success() && by_name {
            continue;
        }
        if !gate::compiled(&format!("carried_values::{name}"), &out) {
            continue;
        }
        let shown = printed(&image);
        if shown != want {
            return Some(format!("{name}: {backend} prints {shown}, not {want}"));
        }
    }
    None
}

fn assert_rule(rule: &str) {
    let rows = TABLES
        .iter()
        .flat_map(|table| table.lines())
        .filter_map(|line| {
            let mut parts = line.split('\t');
            (parts.next() == Some(rule)).then(|| (parts.next(), parts.next(), parts.next()))
        });
    let rows: Vec<_> = rows.collect();
    assert!(rows.len() > 3, "{rule} has {} rows", rows.len());
    // A few rows at a time: each one starts processes with open files.
    let next = AtomicUsize::new(0);
    let worker = || {
        let mut found = Vec::new();
        while let Some(row) = rows.get(next.fetch_add(1, Ordering::Relaxed)) {
            let (Some(name), Some(want), Some(program)) = *row else {
                panic!("a row of {rule} has four parts");
            };
            let program = program.replace("\\n", "\n");
            found.extend(fault(&format!("{rule}_{name}"), want, &program));
        }
        found
    };
    let faults: Vec<String> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..WORKERS).map(|_| scope.spawn(worker)).collect();
        let found = workers.into_iter().map(|one| one.join().expect("rows"));
        found.flatten().collect()
    });
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

macro_rules! rules {
    ($($rule:ident),* $(,)?) => {
        $(#[test]
        fn $rule() {
            assert_rule(stringify!($rule));
        })*

        #[test]
        fn each_row_has_a_rule() {
            let known = [$(stringify!($rule)),*];
            let rows = TABLES.iter().flat_map(|table| {
                table.lines().skip_while(|line| !line.starts_with("rule\t")).skip(1)
            });
            for row in rows {
                let rule = row.split('\t').next().unwrap_or_default();
                assert!(known.contains(&rule), "no test reads the rule {rule}");
            }
        }
    };
}

rules!(
    continue_in_a_guard,
    exit_in_a_loop_head,
    type_of_a_counter,
    branch_that_returns,
    none_in_the_last_arm,
    later_payload_of_a_none,
    one_type_on_each_way,
    value_at_each_end,
    return_with_a_value,
    arms_that_take_each_value,
    pattern_of_the_matched_type,
    number_of_a_variant,
    operator_behind_a_brace,
    literal_of_the_matched_type,
    number_beside_a_counter,
    later_payload_of_a_result,
    answer_of_std,
    number_on_one_way,
    number_in_a_later_payload,
    value_of_a_later_payload,
    width_of_a_later_payload,
    default_without_a_payload,
    type_of_a_variable,
    no_float_of_a_calculation,
    no_payload_of_two_kinds,
    no_unsigned_value_below_zero,
    no_loop_holds_the_exit,
);
