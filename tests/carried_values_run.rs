// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a loop, a branch, a jump and a match hand on: the value and its type, or a refusal by
//! name. The programs and their answers stand in `tests/fixtures/carried_values.tsv`. The build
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

const TABLE: &str = include_str!("fixtures/carried_values.tsv");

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
    let out = limited.arg("20").arg(image).output().expect("run");
    let shown = String::from_utf8_lossy(&out.stdout);
    let shown = shown.split_whitespace().collect::<Vec<_>>().join(" ");
    match out.status.code() {
        Some(0) => shown,
        other => format!("{shown} and the status {other:?}"),
    }
}

/// What is wrong with the row, if anything is.
fn fault(name: &str, want: &str, program: &str) -> Option<String> {
    let dir = scratch_dir("carried_values").join(name);
    std::fs::create_dir_all(&dir).expect("folder");
    std::fs::write(dir.join("main.mind"), program).expect("source");
    let refused = want.starts_with('E') || want.contains("::");
    let check = mindc(&dir, &["check", "--no-fmt", "main.mind"]);
    let log = text(&check);
    let named = log.contains("error") && log.contains(want);
    if refused != !check.status.success() || (refused && !named) {
        return Some(format!("{name}: check gives\n{log}"));
    }
    for backend in ["mlir", "native"] {
        let image = dir.join(format!("{backend}.out"));
        let _ = std::fs::remove_file(&image);
        let to = format!("--out={}", image.display());
        let out = mindc(&dir, &["build", "--backend", backend, &to, "main.mind"]);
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
    let rows = TABLE.lines().filter_map(|line| {
        let mut parts = line.split('\t');
        (parts.next() == Some(rule)).then(|| (parts.next(), parts.next(), parts.next()))
    });
    let rows: Vec<_> = rows.collect();
    assert!(rows.len() > 3, "{rule} has {} rows", rows.len());
    let faults: Vec<String> = std::thread::scope(|scope| {
        let runs = rows.iter().map(|row| {
            let (Some(name), Some(want), Some(program)) = *row else {
                panic!("a row of {rule} has four parts");
            };
            let program = program.replace("\\n", "\n");
            scope.spawn(move || fault(&format!("{rule}_{name}"), want, &program))
        });
        let runs: Vec<_> = runs.collect();
        runs.into_iter()
            .filter_map(|run| run.join().expect("row"))
            .collect()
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
            let rows = TABLE.lines().skip_while(|line| !line.starts_with("rule\t")).skip(1);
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
);
