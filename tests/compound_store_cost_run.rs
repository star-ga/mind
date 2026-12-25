// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A compound store in the index of a compound store: each level is parsed, checked and lowered
//! one time, so the cost grows with the length of the text and not with its power of two. The
//! measure is the number of lines of the MLIR text, never a clock.
//!
//! Mutant that turns it red: `is_plain` true for a block (`parser/compound.rs`).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test compound_store_cost_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::{Command, Output};

use common::project_parity::{assert_both, assert_refused};
use common::{require_mindc, scratch_dir};

const FIX: &str = "let mut a: [i64; 3] = [1, 10, 100];";
const DYN: &str = "let mut a: array<i64> = [1, 10, 100];";

/// `depth` stores, each one in the index of the next.
fn nested(array: &str, depth: usize) -> String {
    let mut stmt = String::from("a[0] += 1;");
    for _ in 1..depth {
        stmt = format!("a[{{ {stmt} 0 }}] += 1;");
    }
    format!("fn score() -> i64 {{ {array} {stmt} return a[0]; }}")
}

fn emit_mlir(name: &str, main: &str) -> Output {
    let file = scratch_dir("compound_store").join(format!("{name}.mind"));
    std::fs::write(
        &file,
        format!("{main}\nfn main() -> i64 {{ return score(); }}\n"),
    )
    .expect("write the program");
    Command::new(require_mindc())
        .arg(&file)
        .arg("--emit-mlir")
        .output()
        .expect("spawn mindc")
}

/// Each level adds the same number of lines to the MLIR text: no level is lowered two times.
/// The count at depth 8 ends the test before a doubling can fill the memory at depth 40.
#[test]
fn a_nested_store_costs_the_same_at_each_level() {
    let lines = |depth: usize| {
        let out = emit_mlir(&format!("depth{depth}"), &nested(DYN, depth));
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "depth {depth}: {log}");
        out.stdout.iter().filter(|b| **b == b'\n').count()
    };
    let (two, four) = (lines(2), lines(4));
    let level = (four - two) / 2;
    assert!(level > 0, "each level has instructions");
    for depth in [8, 40] {
        assert_eq!(lines(depth), two + level * (depth - 2), "depth {depth}");
    }
    assert_both("depth40", &nested(DYN, 40), &[], 41);
}

/// Each level adds 1 to `a[0]`, which starts at 1: the value is the depth and 1.
#[test]
fn a_nested_store_has_its_value() {
    for (kind, array) in [("fixed", FIX), ("list", DYN)] {
        for depth in [1, 2, 3, 8, 40] {
            let stem = format!("value_{kind}{depth}");
            assert_both(&stem, &nested(array, depth), &[], depth as i64 + 1);
        }
    }
}

/// A store in the fixed array of a record, inside an expression, is refused by name.
#[test]
fn a_refused_nested_store_ends_with_its_reason() {
    let mut stmt = String::from("s.a[0] += 1;");
    for _ in 1..40 {
        stmt = format!("s.a[{{ {stmt} 0 }}] += 1;");
    }
    let main = format!(
        "struct P {{ a: [i64; 3] }}\nfn score() -> i64 {{ let mut s = P {{ a: [1, 10, 100] }}; \
         {stmt} return s.a[0]; }}"
    );
    let needles = ["E6009", "store in a fixed array inside"];
    assert_refused("depth40_field", &main, &[], &needles);
}

/// The calls of an index print: one line for the call, then the element.
#[test]
fn a_call_in_the_index_prints_once() {
    let dir = scratch_dir("compound_store_print");
    let exe = dir.join("p.bin");
    std::fs::write(
        dir.join("main.mind"),
        "fn f() -> i64 { print(7); return 1; }\n\
         fn main() -> i64 { let mut a: [i64; 3] = [10, 20, 30]; a[f()] += 5; print(a[1]); \
         return 0; }\n",
    )
    .expect("write the program");
    let toml = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    std::fs::write(dir.join("Mind.toml"), toml).expect("write the manifest");
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    if !common::gate::compiled("compound_store_print", &out) {
        return;
    }
    let ran = Command::new(&exe).output().expect("run the executable");
    assert_eq!(String::from_utf8_lossy(&ran.stdout), "7\n25\n");
}
