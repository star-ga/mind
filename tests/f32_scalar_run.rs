// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Scalar `f32` arithmetic with a float constant builds, and it runs in `f32`: also in a
//! loop that changes the variable. A constant beside an `f32` is an `f32`, as in
//! `let a: f32 = 0.1`.
//!
//! The image and `mindc test` give the same value for each program here.
//!
//! Mutants that turn this red: `f32_beside` without its cast (no program builds);
//! `f32_result` without its cast (`a_value_between_two_steps` in `mindc test`);
//! `f32_taken` without its cast (`an_f64_name_takes_it_in` in `mindc test`);
//! `single` that answers yes for every name (`a_value_of_an_if_keeps_building`).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test f32_scalar_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::Path;
use std::process::{Command, Output};

use common::{require_mindc, scratch_dir};

const RIGHT: &[(&str, &str)] = &[
    (
        "constants",
        "fn main() -> i64 {\n\
         let a: f32 = 1.5;\n\
         let b: f32 = a * 2.0;\n\
         if b > 2.9 && 3.0 * a == 4.5 && a - 0.5 == 1.0 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "a_loop_that_changes_it",
        "fn main() -> i64 {\n\
         let mut s: f32 = 0.0;\n\
         let mut i: i64 = 0;\n\
         while i < 8 {\n\
         s = s + 1.5;\n\
         i = i + 1;\n\
         }\n\
         if s > 11.9 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "each_step_rounds",
        "fn main() -> i64 {\n\
         let mut s: f32 = 16777216.0;\n\
         let mut i: i64 = 0;\n\
         while i < 4 {\n\
         s = s + 1.0;\n\
         i = i + 1;\n\
         }\n\
         if s == 16777216.0 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "ten_tenths_of_a_for_loop",
        "fn main() -> i64 {\n\
         let mut s: f32 = 0.0;\n\
         for i in 0..10 {\n\
         s += 0.1;\n\
         }\n\
         if s > 1.0 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "nested_loops",
        "fn main() -> i64 {\n\
         let mut s: f32 = 0.0;\n\
         for i in 0..3 {\n\
         let mut j: i64 = 0;\n\
         while j < 4 {\n\
         s = s + 0.25;\n\
         j = j + 1;\n\
         }\n\
         }\n\
         if s == 3.0 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "the_constant_is_an_f32",
        "fn main() -> i64 {\n\
         let a: f32 = 0.1;\n\
         if a == 0.1 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "a_value_between_two_steps",
        "fn main() -> i64 {\n\
         let a: f32 = 16777216.0;\n\
         if a + 1.0 == a && a + 1.0 + 1.0 == a { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "negative_zero",
        "fn main() -> i64 {\n\
         let z: f32 = -0.0;\n\
         let w: f64 = (z * 2.0) as f64;\n\
         if z == 0.0 && __mind_f64_to_bits(w) < 0 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "argument_and_result",
        "fn h(x: f32) -> f32 { x + 0.5 }\n\
         fn main() -> i64 {\n\
         let a: f32 = 1.5;\n\
         if h(a) > 1.9 && h(a) < 2.1 && h(0.1) == 0.6 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "an_f64_name_takes_it_in",
        "fn main() -> i64 {\n\
         let d: f64 = 0.1;\n\
         let mut a: f32 = 0.0;\n\
         a = d;\n\
         let w: f64 = a as f64;\n\
         if w > d && a == 0.1 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "to_and_from_i64",
        "fn main() -> i64 {\n\
         let n: i64 = 16777217;\n\
         let f: f32 = n as f32;\n\
         let g: f32 = f + 1.0;\n\
         if (g as i64) == 16777216 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "f64_stays_f64",
        "fn main() -> i64 {\n\
         let mut s: f64 = 16777216.0;\n\
         let mut t: f64 = 0.0;\n\
         let mut i: i64 = 0;\n\
         while i < 4 {\n\
         s = s + 1.0;\n\
         i = i + 1;\n\
         }\n\
         for k in 0..10 {\n\
         t += 0.1;\n\
         }\n\
         if s == 16777220.0 && t < 1.0 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "a_value_of_an_if_keeps_building",
        "fn pick(c: bool) -> i64 {\n\
         let b: f32 = if c { 1.5 } else { 2.5 };\n\
         let mut d: f32 = 0.5;\n\
         d = if c { 1.5 } else { 2.5 };\n\
         if b > 1.0 && b < 2.0 && d > 1.0 { return 42; }\n\
         return 1;\n\
         }\n\
         fn main() -> i64 {\n\
         pick(true)\n\
         }\n",
    ),
    (
        "a_value_of_a_match_keeps_building",
        "fn pick(c: i64) -> i64 {\n\
         let b: f32 = match c {\n\
         0 => 1.5,\n\
         _ => 2.5,\n\
         };\n\
         if b > 1.0 { return 42; }\n\
         return 1;\n\
         }\n\
         fn main() -> i64 {\n\
         pick(0)\n\
         }\n",
    ),
];

/// A name or an expression of literals keeps its `f64`: the mix with an `f32` is not built.
const REFUSED: &[(&str, &str)] = &[
    (
        "an_f64_name",
        "fn main() -> i64 {\n\
         let d: f64 = 2.0;\n\
         let a: f32 = 1.5;\n\
         if a * d > 2.9 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
    (
        "an_expression_of_literals",
        "fn main() -> i64 {\n\
         let a: f32 = 1.5;\n\
         if a + (1.0 + 0.5) > 2.9 { return 42; }\n\
         return 1;\n\
         }\n",
    ),
];

fn mindc(dir: &Path, args: &[&str]) -> Output {
    Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

fn build(name: &str, source: &str) -> (std::path::PathBuf, Output) {
    let dir = scratch_dir("f32_scalar").join(name);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    std::fs::write(dir.join("main.mind"), source).expect("write source");
    let out = mindc(
        &dir,
        &[
            "build",
            "--backend=mlir",
            "--emit=binary",
            "--out=x",
            "main.mind",
        ],
    );
    (dir, out)
}

#[test]
fn the_image_and_the_test_runner_agree() {
    let mut failed = Vec::new();
    for (name, source) in RIGHT {
        let (dir, out) = build(name, source);
        if !out.status.success() || !dir.join("x").exists() {
            failed.push(format!(
                "{name}: no image: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
            continue;
        }
        let status = Command::new(dir.join("x")).status().expect("run the image");
        if status.code() != Some(42) {
            failed.push(format!("{name}: image status {:?}", status.code()));
        }
        let test = format!("{source}\n#[test]\nfn probe() -> Result<i64, i64> {{ Err(main()) }}\n");
        std::fs::write(dir.join("main.mind"), test).expect("write test source");
        let out = mindc(&dir, &["test", "main.mind"]);
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        if !text.contains("test returned Err(42)") {
            failed.push(format!("{name}: mindc test: {text}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn a_mix_with_an_f64_value_stays_refused() {
    for (name, source) in REFUSED {
        let (dir, out) = build(name, source);
        assert!(
            !dir.join("x").exists(),
            "{name}: an image was made: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let text = String::from_utf8_lossy(&out.stderr);
        assert!(text.contains("mlir-opt"), "{name}: another reason: {text}");
    }
}
