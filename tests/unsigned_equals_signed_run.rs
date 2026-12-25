// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `==` and `!=` of a `u64` or `usize` and a signed integer compare the two numbers. For each pair
//! exactly one of `<`, `==` and `>` is true, in a build and in `mindc test`. The native back end
//! gives the same answer or refuses the program by name.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const UNSIGNED: [u64; 5] = [0, 5, (1 << 63) - 1, 1 << 63, u64::MAX];
const SIGNED: [i64; 4] = [-1, 0, 5, i64::MIN];

/// `T` is the unsigned type. Each bit of the result of `of` is the answer of one comparison.
const HEAD: &str = r#"import std.vec;
import std.map;

struct Row {
    wide: T,
    low: i64,
}

fn b(c: bool) -> i64 {
    if c { 1 } else { 0 }
}

fn given(x: T) -> T {
    x
}

fn low(n: i64) -> i64 {
    n
}

fn same(x: T, n: i64) -> bool {
    x == n
}

fn of(x: T, n: i64) -> i64 {
    let mut got: i64 = b(x < n) + 2 * b(x == n) + 4 * b(x > n) + 8 * b(x != n);
    got = got + 16 * b(n == x) + 32 * b(n != x);
    if x == n { got = got + 64; }
    let held: bool = n != x;
    if held { got = got + 128; }
    if !(x != n) && same(x, n) { got = got + 256; }
    got
}

fn forms(x: T, n: i64) -> i64 {
    let r: Row = Row { wide: x, low: n };
    let w: Vec<T> = vec_push(vec_new(), x);
    let v: Vec<i64> = vec_push(vec_new(), n);
    let mut m: map<i64, T> = map_new();
    m = map_insert(m, 1, x);
    let mut got: i64 = b(given(x) == low(n)) + 2 * b(r.wide == r.low);
    got = got + 4 * b(vec_get(w, 0) == vec_get(v, 0)) + 8 * b(map_get(m, 1) == n);
    got + 16 * b(low(n) == given(x)) + 32 * b(r.low == r.wide)
}

"#;

fn answers(x: u64, n: i64) -> [i64; 2] {
    let (x, n) = (i128::from(x), i128::from(n));
    let (same, other) = (i64::from(x == n), i64::from(x != n));
    let order = i64::from(x < n) + 4 * i64::from(x > n);
    [
        order + same * (2 + 16 + 64 + 256) + other * (8 + 32 + 128),
        same * 63,
    ]
}

/// A written `i64::MIN` is a sum: its digits alone are no `i64`.
fn number(n: i64) -> String {
    match n {
        i64::MIN => "-9223372036854775807 - 1".to_string(),
        _ => n.to_string(),
    }
}

/// Each calculation of the program with its number: every pair, and the written `n`.
fn rows() -> Vec<(String, i64)> {
    let mut all = Vec::new();
    for x in UNSIGNED {
        for n in SIGNED {
            let [of, forms] = answers(x, n);
            all.push((format!("of({x}, {})", number(n)), of));
            all.push((format!("forms({x}, {})", number(n)), forms));
        }
        for n in [0, 5] {
            let same = i64::from(i128::from(x) == i128::from(n));
            all.push((format!("b(given({x}) == {n})"), same));
            all.push((format!("b({n} != given({x}))"), 1 - same));
        }
    }
    all
}

fn write(name: &str, source: &str) -> PathBuf {
    let dir = common::scratch_dir(&format!("unsigned_equals_{name}"));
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

fn build(backend: &str, path: &Path) -> (Output, PathBuf) {
    let bin = path.with_extension(backend);
    let out = format!("--out={}", bin.display());
    let args = [
        "build",
        "--backend",
        backend,
        "--emit=binary",
        "--no-cache",
        &out,
    ];
    (mindc(&args, path), bin)
}

fn table(ty: &str) {
    let head = HEAD
        .replace(": T", &format!(": {ty}"))
        .replace("<T>", &format!("<{ty}>"))
        .replace(", T>", &format!(", {ty}>"))
        .replace("-> T", &format!("-> {ty}"));
    let rows = rows();
    let prints: String = rows
        .iter()
        .map(|(of, _)| format!("    print({of});\n"))
        .collect();
    let source = format!("{head}fn main() -> i64 {{\n{prints}    return 0;\n}}\n");
    let (done, bin) = build("mlir", &write(ty, &source));
    assert!(done.status.success(), "{}", said(&done));
    let ran = Command::new(&bin).output().expect("run the program");
    let got = String::from_utf8_lossy(&ran.stdout).into_owned();
    let got: Vec<i64> = got
        .split_whitespace()
        .map(|n| n.parse().expect("a number"))
        .collect();
    assert_eq!(got.len(), rows.len());
    for ((of, want), got) in rows.iter().zip(&got) {
        assert_eq!(got, want, "{ty}: {of}");
    }
    let asserts: String = rows
        .iter()
        .map(|(of, want)| format!("    assert {of} == {want};\n"))
        .collect();
    let source = format!("{head}#[test]\nfn values() {{\n{asserts}}}\n");
    let done = mindc(&["test"], &write(&format!("{ty}_test"), &source));
    let text = said(&done);
    assert!(
        done.status.success() && text.contains("1 passed"),
        "{ty}: {text}"
    );
}

#[test]
fn a_u64_equals_the_same_number_only() {
    table("u64");
}

#[test]
fn a_usize_equals_the_same_number_only() {
    table("usize");
}

#[test]
fn the_native_back_end_is_right_or_refuses() {
    let programs = [
        "fn eq(x: u64, m: i64) -> i64 {\n    if x == m { return 1; }\n    return 2;\n}\n\n\
         fn main() -> i64 {\n    return eq(18446744073709551615, -1);\n}\n",
        "fn main() -> i64 {\n    let x: usize = 18446744073709551615;\n    let m: i32 = -1;\n    \
         if x == m { return 1; }\n    return 2;\n}\n",
        "fn main() -> i64 {\n    let t = 18446744073709551615;\n    let m: i64 = -1;\n    \
         if t != m { return 2; }\n    return 1;\n}\n",
    ];
    for (i, source) in programs.iter().enumerate() {
        let (done, bin) = build("native", &write(&format!("native_{i}"), source));
        if done.status.success() {
            let ran = Command::new(&bin).status().expect("run the program");
            assert_eq!(ran.code(), Some(2), "program {i}");
        } else {
            assert!(
                said(&done).contains("error[backend-native]"),
                "{i}: {}",
                said(&done)
            );
            assert!(!bin.exists(), "program {i} has no program");
        }
    }
}
