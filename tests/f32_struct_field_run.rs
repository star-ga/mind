// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! An `f32` field of a struct builds, and it is an `f32`: the value is rounded on the way in
//! and every operation on it runs in `f32`.
//!
//! The image and `mindc test` give the same value for each program here.
//!
//! Mutants that turn this red: `from_slot` without its narrowing step for an `f32` (the
//! programs stop in the build or take the number as an `f64`); a struct schema of the
//! evaluator without its `f32` fields (`rounded_on_the_way_in`, in `mindc test`).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test f32_struct_field_run`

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
        "compare",
        "struct V { x: f32 }\n\
         fn main() -> i64 {\n\
         let a: V = V { x: 2.5 };\n\
         if a.x > 2.0 && a.x < 3.0 && a.x == 2.5 { return 42; }\n\
         return 1;\n}\n",
    ),
    (
        "rounded_on_the_way_in",
        "struct V { x: f32 }\n\
         fn main() -> i64 {\n\
         let d: f64 = 0.1;\n\
         let a: V = V { x: d };\n\
         let w: f64 = a.x as f64;\n\
         if w > 0.1 { return 42; }\n\
         return 1;\n}\n",
    ),
    (
        "negative_zero",
        "struct V { x: f32, y: f32 }\n\
         fn main() -> i64 {\n\
         let a: V = V { x: 0.0, y: -0.0 };\n\
         let p: f64 = a.x as f64;\n\
         let n: f64 = a.y as f64;\n\
         if a.x == a.y && __mind_f64_to_bits(n) < 0 && __mind_f64_to_bits(p) == 0 { return 42; }\n\
         return 1;\n}\n",
    ),
    (
        "assigned_in_f32",
        "struct V { x: f32, n: i64 }\n\
         fn main() -> i64 {\n\
         let mut a: V = V { x: 0.5, n: 7 };\n\
         a.x = 16777216.0;\n\
         a.x = a.x + 1.0;\n\
         if a.x == 16777216.0 && a.n == 7 { return 42; }\n\
         return 1;\n}\n",
    ),
    (
        "argument_and_result",
        "struct V { x: f32, y: f32 }\n\
         fn h(p: f32, q: f32) -> f32 { p * q + 0.5 }\n\
         fn make(x: f32) -> V { V { x: x, y: 4.0 } }\n\
         fn get(v: V) -> f32 { v.x }\n\
         fn main() -> i64 {\n\
         let v: V = make(2.5);\n\
         if get(v) + 0.5 == 3.0 && h(v.x, v.y) == 10.5 { return 42; }\n\
         return 1;\n}\n",
    ),
    (
        "two_operands",
        "struct V { x: f32, y: f32 }\n\
         fn main() -> i64 {\n\
         let v: V = V { x: 1.5, y: 2.5 };\n\
         let c: f32 = v.x * v.y - v.y / v.x;\n\
         let n: i64 = (v.y * 2.0) as i64;\n\
         if v.x < v.y && v.x != v.y && c > 2.0 && c < 2.5 && n == 5 && 2.0 * v.x == 3.0 {\n\
         return 42; }\n\
         return 1;\n}\n",
    ),
    (
        "from_an_integer",
        "struct V { x: f32 }\n\
         fn main() -> i64 {\n\
         let n: i64 = 16777217;\n\
         let a: V = V { x: n as f32 };\n\
         if (a.x as i64) == 16777216 { return 42; }\n\
         return 1;\n}\n",
    ),
];

/// An `f32` field beside an `f64` name has two widths: it is not built.
const REFUSED: &str = "struct V { x: f32 }\n\
    fn main() -> i64 {\n\
    let d: f64 = 2.0;\n\
    let a: V = V { x: 1.5 };\n\
    if a.x * d > 2.9 { return 42; }\n\
    return 1;\n}\n";

fn mindc(dir: &Path, args: &[&str]) -> Output {
    Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

fn build(name: &str, source: &str) -> (std::path::PathBuf, Output) {
    let dir = scratch_dir("f32_struct_field").join(name);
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
fn a_mix_with_an_f64_name_stays_refused() {
    let (dir, out) = build("mixed", REFUSED);
    assert!(
        !dir.join("x").exists(),
        "an image was made: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(
        text.contains("mlir-opt"),
        "refused for another reason: {text}"
    );
}
