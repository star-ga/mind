// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A constant without a type and a loop range of an imported module answer for the numbers beside a
//! `u64`, in a build and in `mindc test`. `==` with such a constant and a pattern `-1` are refused,
//! and the cast `as u64` finds the mark.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::{Command, Output};

const PROJECT: &str = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
                       [build]\nentry = \"src/main.mind\"\n";

/// Each function catches the mutant that leaves its place of the imported file as it was.
const CONSTS: &str = r#"pub const LOW = -1;
pub const AGAIN = LOW;

pub fn pick(t: u64) -> i64 {
    match t { 18446744073709551615 => 1, _ => 2 }
}

pub fn turns(x: u64) -> i64 {
    let mut n: i64 = 0;
    for _i in -1..x {
        n = n + 1;
    }
    n
}
"#;

const MAIN: &str = r#"import consts;

fn said() -> i64 {
    let x: u64 = 7;
    let t: u64 = 18446744073709551615;
    let a = if x > consts.LOW { 1 } else { 0 };
    let b = if x > AGAIN { 1 } else { 0 };
    let c = if t == consts.LOW as u64 { 1 } else { 0 };
    a * 1000 + b * 100 + c * 10 + consts.pick(t) * 10000 + consts.turns(2) * 100000
}

fn main() -> i64 {
    print(said());
    return 0;
}

#[test]
fn values() {
    assert(said() == 311110);
}
"#;

fn said(out: &Output) -> String {
    String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned()
}

#[test]
fn an_imported_constant_pattern_and_range_answer_for_the_numbers() {
    let dir = common::scratch_dir("unsigned_imported_places");
    let _ = std::fs::remove_dir_all(&dir);
    for (path, text) in [
        ("Mind.toml", PROJECT),
        ("src/consts.mind", CONSTS),
        ("src/main.mind", MAIN),
    ] {
        let path = dir.join(path);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        std::fs::write(path, text).expect("write");
    }
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let mindc = |args: &[&str]| {
        Command::new(common::require_mindc())
            .args(args)
            .current_dir(&dir)
            .output()
            .expect("run mindc")
    };
    let bin = dir.join("p.bin");
    let out = format!("--out={}", bin.display());
    let done = mindc(&[
        "build",
        "--backend",
        "mlir",
        "--emit=binary",
        "--no-cache",
        &out,
    ]);
    assert!(done.status.success(), "{}", said(&done));
    let ran = Command::new(&bin).output().expect("run the program");
    assert_eq!(String::from_utf8_lossy(&ran.stdout).trim(), "311110");

    let done = mindc(&["test", "src/main.mind"]);
    let text = said(&done);
    assert!(done.status.success(), "test: {text}");
    assert!(text.contains("1 passed"), "test: {text}");

    // Without its cast the constant is a number below 0, and no `u64` is: refused at its place.
    let main = MAIN.replace("consts.LOW as u64", "consts.LOW");
    assert_ne!(main, MAIN);
    std::fs::write(dir.join("src/main.mind"), main).expect("write");
    let done = mindc(&["check", "--no-fmt", "src"]);
    let text = said(&done);
    let place = "main.mind:8:16: error: a `u64` is never below 0, so this comparison";
    assert!(!done.status.success() && text.contains(place), "{text}");
    assert!(text.contains("write `consts.LOW as u64`"), "{text}");
}
