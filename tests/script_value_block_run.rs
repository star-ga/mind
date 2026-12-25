// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Statements at the top level of a file, without a `fn main`: a block, an `if` or a `match` that
//! stands as a value and assigns a name from outside keeps the assignment, as in a function. The
//! condition of a `while` runs before each iteration, the ends of a `for` run one time.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test script_value_block_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

use std::process::Command;

mod common;
use common::{gate, require_mindc, scratch_dir};

const START: &str = "let mut x = 0;\nlet mut i = 0;\nlet mut k = 0;\n";

/// What the MLIR executable of the file `text` writes, or `None` where the host has no MLIR tools.
fn printed(stem: &str, text: &str) -> Option<String> {
    let dir = scratch_dir("script_value_block").join(stem);
    std::fs::create_dir_all(&dir).expect("a folder");
    std::fs::write(dir.join("p.mind"), text).expect("write the program");
    let exe = dir.join("p.bin");
    let _ = std::fs::remove_file(&exe);
    let out = Command::new(require_mindc())
        .args(["build", "p.mind", "--backend", "mlir", "--emit=binary"])
        .arg("--no-cache")
        .arg(format!("--out={}", exe.display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    if !gate::compiled(&format!("script_value_block::{stem}"), &out) {
        return None;
    }
    let ran = Command::new(&exe).output().expect("run the executable");
    let words = String::from_utf8(ran.stdout).expect("text output");
    Some(words.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// Each row prints `right`, as a script and as the body of `fn main`.
fn prints(rows: &[(&str, &str, &str)]) {
    for (stem, text, right) in rows {
        let script = format!("{START}{text}\n");
        let main = format!("fn main() {{\n{script}}}\n");
        for (kind, program) in [("script", &script), ("main", &main)] {
            if let Some(out) = printed(&format!("{kind}_{stem}"), program) {
                assert_eq!(out, *right, "{kind} {stem}:\n{program}");
            }
        }
    }
}

#[test]
fn a_value_keeps_what_it_assigns() {
    prints(&[
        ("let", "let y = { k = k + 1; 3 };\nprint(y + k);", "4"),
        ("assign", "x = { k = k + 1; 3 };\nprint(x + k);", "4"),
        ("self", "k = { k = k + 5; k + 1 };\nprint(k);", "6"),
        (
            "if",
            "let y = if i == 0 { k = k + 1; 3 } else { 4 };\nprint(y + k);",
            "4",
        ),
        (
            "match",
            "let y = match i { 0 => { k = k + 1; 3 }, _ => 4, };\nprint(y + k);",
            "4",
        ),
        (
            "operands",
            "let y = { k = k + 1; k } * 10 + { k = k + 1; k };\nprint(y + k);",
            "14",
        ),
        ("print", "print({ k = k + 1; 3 } + k);\nprint(k);", "4 1"),
    ]);
}

#[test]
fn a_condition_keeps_what_it_assigns() {
    prints(&[
        (
            "if",
            "if { k = k + 1; 1 } > 2 { x = 10; } else { x = 20 + k; }\nprint(x + k);",
            "22",
        ),
        (
            "and",
            "if true && { k = k + 1; k > 0 } { x = 10; }\nprint(x + k);",
            "11",
        ),
        (
            "and_not_run",
            "if false && { k = k + 1; k > 0 } { x = 10; }\nprint(x + k);",
            "0",
        ),
        (
            "match",
            "match { k = k + 1; k } { 1 => { x = 7; }, _ => { x = 9; }, }\nprint(x + k);",
            "8",
        ),
        (
            "while",
            "while i < { k = k + 1; 3 } { x = x + 2 * k; i = i + 1; }\nprint(x);\nprint(k);",
            "12 4",
        ),
        (
            "while_with_jumps",
            "while { k = k + 1; i < 5 } { i = i + 1; if i == 2 { continue; }\n    \
             if i == 4 { break; } x = x + k; }\nprint(x);\nprint(k);",
            "4 4",
        ),
        (
            "for",
            "for j in { k = k + 1; 1 }..{ k = k + 1; 3 } { x = x + j + k; }\nprint(x);\nprint(k);",
            "7 2",
        ),
    ]);
}

/// What a later statement shows of a name holds for the statements before and behind it: a name
/// that begins as a plain number and takes a `u64` in a loop is one everywhere.
// Mutant: each statement of a script is typed alone.
#[test]
fn a_later_statement_says_the_type_of_a_name() {
    let big = "(0 - 1) as u64";
    let rows = [
        (
            "loop",
            format!(
                "while i < 1 {{ x = {big}; i = i + 1; }}\nprint(x / 2);\nif x > 5 {{ print(1); }}"
            ),
            "9223372036854775807 1",
        ),
        (
            "greatest",
            format!("let xs = [{big}, 3];\nfor v in xs {{ if v > x {{ x = v; }} }}\nprint(x / 2);"),
            "9223372036854775807",
        ),
        (
            "least",
            format!(
                "let xs = [{big}, 3];\nx = xs[0];\nfor v in xs {{ if v < x {{ x = v; }} }}\nprint(x);"
            ),
            "3",
        ),
        (
            "second_name",
            format!("for j in 0..2 {{ x = {big}; k = x; }}\nprint(k / 2);"),
            "9223372036854775807",
        ),
        (
            "signed",
            format!("for j in 0..2 {{ x = x - 1; }}\nprint(x / 2);\nk = {big};\nprint(k / 2);"),
            "-1 9223372036854775807",
        ),
    ];
    let rows: Vec<(&str, &str, &str)> = rows.iter().map(|(s, t, r)| (*s, &**t, *r)).collect();
    prints(&rows);
}
