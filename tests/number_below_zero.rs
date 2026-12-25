// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number that is known to be below 0 beside an unsigned value is refused at its place, in `==`, in
//! `!=` and in a pattern: written, or a constant. The compiler compared the 64 bits, and `-1` was the
//! number with all bits set. Beside a signed value, with a cast, and as a large written number such
//! a place stays as it is.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const UNSIGNED: [&str; 5] = ["u8", "u16", "u32", "u64", "usize"];

/// Each place at the mark `@` is a number below 0 beside an unsigned value.
const REFUSED: &str = r#"const LOW = -1;
const TYPED: i64 = -7;
const AGAIN = LOW;

struct P {
    a: i64,
    b: T,
}

enum E {
    Of(T),
    With { x: i64, y: T },
    Bare,
}

fn plain(x: T) -> i64 {
    match x {
        @-1 => 1,
        _ => 0,
    }
}

fn second(x: T) -> i64 {
    match x { 5 => 1, @-7 => 2, _ => 0 }
}

fn spaced(x: T) -> i64 {
    match x { @- 1 if x > 3 => 1, _ => 0 }
}

fn some(o: Option<T>) -> i64 {
    match o {
        Some(@-1) => 1,
        Some(_) => 2,
        None => 0,
    }
}

fn ok(r: Result<T, i64>) -> i64 {
    match r {
        Ok(@-1) => 1,
        Ok(_) => 2,
        Err(-1) => 3,
        Err(_) => 0,
    }
}

fn pair(x: i64, y: T) -> i64 {
    match (x, y) {
        (-1, @-2) => 1,
        (_, _) => 0,
    }
}

fn of(e: E) -> i64 {
    match e {
        E::Of(@-1) => 1,
        E::Of(_) => 2,
        E::With { x: -1, y: @-3 } => 3,
        _ => 0,
    }
}

fn equal(x: T, w: P) -> i64 {
    let a = @x == -1;
    let b = @-5 != x;
    let c = @x == LOW;
    let d = @TYPED != x;
    if @(x) == (AGAIN) { return 1; }
    while @w.b != LOW { return 2; }
    if x > 3 && !(@x == -1) { return 3; }
    0
}

fn main() -> i64 {
    return 0;
}

#[test]
fn one() {
    assert main() == 0;
}
"#;

/// Signed values with a pattern below 0, and unsigned ones with each other number: the program ends
/// with 0 when each arm is the right one.
const KEPT: &str = r#"const LOW = -1;
const END: i64 = -1;

fn down() -> i64 {
    let a: array<i64> = [1, 2, 3, 4];
    let mut i: usize = 3;
    let mut s: i64 = 0;
    while i != END as usize {
        s = s + a[i];
        i = i - 1;
    }
    s
}

fn marked(n: i64) -> u64 {
    if n > 3 { return 7; }
    LOW as u64
}

fn signed(x: i64) -> i64 {
    match x { -1 => 1, -7 => 2, _ => 0 }
}

fn narrow(x: i32) -> i64 {
    match x { -1 => 1, _ => 0 }
}

fn wide(x: u64) -> i64 {
    match x { 18446744073709551615 => 1, 0 => 2, _ => 0 }
}

fn main() -> i64 {
    let all: u64 = 18446744073709551615;
    if signed(-1) != 1 { return 1; }
    if signed(-7) != 2 { return 2; }
    if narrow(-1) != 1 { return 3; }
    if wide(all) != 1 { return 4; }
    if wide(0) != 2 { return 5; }
    if down() != 10 { return 9; }
    if marked(1) != LOW as u64 { return 10; }
    if marked(9) == -1 as u64 { return 11; }
    let below: i64 = 0 - 1;
    if below != LOW { return 12; }
    if below != -1 { return 13; }
    return 0;
}
"#;

fn write(name: &str, source: &str) -> PathBuf {
    let dir = common::scratch_dir(&format!("number_below_zero_{name}"));
    let path = dir.join(format!("{name}.mind"));
    std::fs::write(&path, source).expect("test program");
    path
}

fn mindc(args: &[&str], path: &Path) -> Output {
    Command::new(common::require_mindc())
        .args(args)
        .arg(path)
        .output()
        .expect("run mindc")
}

fn said(out: &Output) -> String {
    String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned()
}

#[test]
fn a_number_below_zero_beside_an_unsigned_value_is_refused_at_its_place() {
    for ty in UNSIGNED {
        let source = REFUSED
            .replace(": T", &format!(": {ty}"))
            .replace("<T", &format!("<{ty}"))
            .replace("Of(T)", &format!("Of({ty})"));
        let mut places = Vec::new();
        for (at, line) in source.lines().enumerate() {
            places.extend(
                line.find('@')
                    .map(|column| format!(":{}:{}:", at + 1, column + 1)),
            );
        }
        assert_eq!(places.len(), 15, "{ty}: positive control");
        let path = write(ty, &source.replace('@', ""));
        // A `usize` is a `u64` to the check, and the cast to it is right for both.
        let name = if ty == "usize" { "u64" } else { ty };
        let why = format!("error: a `{name}` is never below 0, so this ");
        for args in [&["check", "--no-fmt", "--no-lint"][..], &["test"]] {
            let out = mindc(args, &path);
            let text = said(&out);
            assert!(!out.status.success(), "{ty}: {text}");
            let found: Vec<_> = text.lines().filter(|line| line.contains(&why)).collect();
            if args[0] == "check" {
                assert_eq!(found.len(), places.len(), "{ty}: {text}");
                assert!(
                    text.contains(&format!("write `TYPED as {name}`")),
                    "{ty}: {text}"
                );
                assert!(
                    text.contains("write the number that you mean"),
                    "{ty}: {text}"
                );
                for place in &places {
                    assert!(
                        found.iter().any(|l| l.contains(place)),
                        "{ty} {place}: {text}"
                    );
                }
            } else {
                assert!(!found.is_empty() || text.contains("E2001"), "{ty}: {text}");
            }
        }
        let bin = path.with_extension("bin");
        let out = format!("--out={}", bin.display());
        for backend in ["mlir", "native"] {
            let args = [
                "build",
                "--backend",
                backend,
                "--emit=binary",
                "--no-cache",
                &out,
            ];
            let done = mindc(&args, &path);
            assert!(
                !done.status.success() && !bin.exists(),
                "{ty} {backend}: {}",
                said(&done)
            );
        }
    }
}

#[test]
fn signed_values_casts_and_large_numbers_stay() {
    let path = write("kept", KEPT);
    let bin = path.with_extension("bin");
    let out = format!("--out={}", bin.display());
    let done = mindc(
        &[
            "build",
            "--backend",
            "mlir",
            "--emit=binary",
            "--no-cache",
            &out,
        ],
        &path,
    );
    assert!(done.status.success(), "{}", said(&done));
    let ran = Command::new(&bin).status().expect("run the program");
    assert_eq!(ran.code(), Some(0), "the row with this number");
    let test = KEPT.replace("fn main() -> i64 {", "fn score() -> i64 {");
    let test = format!("{test}\n#[test]\nfn rows() {{\n    assert score() == 0;\n}}\n");
    let done = mindc(&["test"], &write("kept_test", &test));
    assert!(
        done.status.success() && said(&done).contains("1 passed"),
        "{}",
        said(&done)
    );
}
