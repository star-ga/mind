// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Every NaN whose bits a program can see is `0x7FF8000000000000` (f32:
//! `0x7FC00000`), and a number keeps its bits: the MLIR build at each level of
//! `--optimize`, and `mindc test`. A host that calls a function of a library is
//! in tests/canonical_nan_host.rs.
//! Each program exists in two forms, with inputs that are read at run time and
//! with literals that the build tools can fold; both give the same bits.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "support/nan_corpus.rs"]
mod nan_corpus;

use common::{gate, mindc_bin, scratch_dir};
use nan_corpus::{Case, Form};
use std::path::Path;
use std::process::Command;

const TARGET: &str = "canonical_nan_run";

/// Build `text` and return the numbers it prints; `None` is a missing tool.
fn printed(dir: &Path, name: &str, text: &str, flags: &[&str]) -> Option<Vec<i64>> {
    std::fs::write(dir.join(format!("{name}.mind")), text).expect("write program");
    let build = Command::new(mindc_bin())
        .current_dir(dir)
        .args(["build", "--emit=binary", "--no-cache"])
        .args(flags)
        .args([&format!("--out={name}"), &format!("{name}.mind")])
        .output()
        .expect("spawn mindc");
    if !gate::compiled(TARGET, &build) {
        return None;
    }
    let run = Command::new(dir.join(name)).output().expect("run image");
    assert_eq!(run.status.code(), Some(0), "{name}: {run:?}");
    let text = String::from_utf8(run.stdout).expect("ASCII numbers");
    Some(text.lines().map(|l| l.parse().expect("i64")).collect())
}

/// One line for each case whose value is not the right one.
fn wrong(cases: &[Case], got: &[i64]) -> Vec<String> {
    assert!(
        !cases.is_empty() && cases.len() == got.len(),
        "values missing"
    );
    let bad = cases.iter().zip(got).filter(|(c, g)| c.right != **g);
    bad.map(|(c, g)| format!("{}: right {:016X}, got {g:016X}", c.name, c.right))
        .collect()
}

#[test]
fn the_mlir_build_shows_one_nan_at_each_level_and_in_both_forms() {
    let dir = scratch_dir(TARGET);
    let mut bad = Vec::new();
    let mut compared = 0;
    for form in [Form::RunTime, Form::Literal] {
        for (part, (text, cases)) in nan_corpus::programs(form).into_iter().enumerate() {
            for level in ["debug", "release", "size"] {
                let name = format!("{form:?}{part}{level}").to_lowercase();
                let flags = ["--backend=mlir", &format!("--optimize={level}")];
                let Some(got) = printed(&dir, &name, &text, &flags) else {
                    return;
                };
                compared += got.len();
                bad.extend(wrong(&cases, &got).iter().map(|l| format!("{name} {l}")));
            }
        }
    }
    let expected = nan_corpus::cases().len() + nan_corpus::kernel_cases().len();
    assert_eq!(compared, expected * 6, "each case, 2 forms, 3 levels");
    assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.join("\n"));
}

/// Cases of the evaluator: it has no division by zero, no `sqrt`, no address of
/// a payload slot and no C call, so those are refused by name and not listed.
fn evaluator_cases() -> Vec<Case> {
    let kinds = [
        "payq", "payneg", "paysig", "payadd", "first", "last", "negfirst",
    ];
    let kinds = kinds
        .into_iter()
        .chain(nan_corpus::NUMBERS.iter().map(|n| n.0));
    let names: Vec<String> = kinds
        .flat_map(|k| ["bits", "same", "call", "array"].map(|p| format!("{k}-{p}")))
        .chain(["from_int".to_string()])
        .collect();
    let mut cases = nan_corpus::cases();
    cases.retain(|c| names.contains(&c.name));
    assert_eq!(cases.len(), names.len(), "a case has another name");
    cases
}

#[test]
fn the_evaluator_gives_the_bits_of_the_built_image() {
    let dir = scratch_dir(TARGET);
    let cases = evaluator_cases();
    let mut text = nan_corpus::head(&cases);
    for (i, case) in cases.iter().enumerate() {
        text.push_str(&nan_corpus::function(i, case, Form::RunTime));
        text.push_str(&format!(
            "#[test]\nfn shown_{i}() -> Result<i64, i64> {{\n    Err(case_{i}(0))\n}}\n"
        ));
    }
    std::fs::write(dir.join("evaluated.mind"), text).expect("write program");
    let out = Command::new(mindc_bin())
        .current_dir(&dir)
        .args(["test", "evaluated.mind"])
        .output()
        .expect("spawn mindc");
    let shown = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    // `Err(value)` is the only way a test shows a number.
    let got: Vec<i64> = shown
        .split("test returned Err(")
        .skip(1)
        .map(|t| t.split(')').next().unwrap().parse().expect("i64"))
        .collect();
    assert_eq!(got.len(), cases.len(), "{shown}");
    let bad = wrong(&cases, &got);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
