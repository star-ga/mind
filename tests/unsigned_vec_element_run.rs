// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A new `Vec` has no element yet: beside a `Vec<u64>`, as another way of one value or as an
//! earlier value of the same name, it keeps the unsigned element. A `Vec` that gets signed values
//! stays signed. A name without a written type for a row of an `array<array<u64>>` reads unsigned
//! elements too. The answers are the same in a build and in `mindc test`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::{Command, Output};

/// The word with all bits set, divided as a `u64`, gives 205; as an `i64` it gives 0. Each case
/// catches the mutant that takes the new `Vec` for a `Vec` of signed words at its join.
const PROGRAM: &str = r#"import std.vec;

fn wide() -> Vec<u64> {
    let big: u64 = 18446744073709551615;
    vec_push(vec_new(), big)
}

fn first_arm(n: i64) -> i64 {
    let w = if n == 1 { vec_new() } else { wide() };
    (vec_get(w, 0) / 3 % 1000) as i64
}

fn last_arm(n: i64) -> i64 {
    let w = match n { 0 => wide(), _ => { vec_new() } };
    (vec_get(w, 0) / 3 % 1000) as i64
}

fn assigned(n: i64) -> i64 {
    let mut w = vec_new();
    if n == 0 { w = wide(); }
    (vec_get(w, 0) / 3 % 1000) as i64
}

fn in_a_loop() -> i64 {
    let mut w = vec_new();
    let mut t: i64 = 0;
    for i in 0..2 {
        if i == 1 { t = (vec_get(w, 0) / 3 % 1000) as i64; }
        w = wide();
    }
    t
}

fn signed(n: i64) -> i64 {
    let mut s = vec_new();
    s = vec_push(s, 0 - 9);
    if n == 1 { s = wide(); }
    vec_get(s, 0) / 3
}

fn of_list(l: array<Vec<u64>>) -> i64 { (vec_get(l[0], 0) / 3 % 1000) as i64 }

fn in_a_list(n: i64) -> i64 {
    let w = if n == 1 { vec_new() } else { wide() };
    let l = [w];
    of_list(l)
}

fn of_option(o: Option<Vec>) -> i64 { match o { Some(v) => vec_get(v, 0), None => 0 } }

fn in_an_option(n: i64) -> i64 {
    let w = if n == 1 { vec_new() } else { wide() };
    let o = Some(w);
    of_option(o)
}

fn main() -> i64 {
    print(first_arm(0)); // = 205
    print(last_arm(0)); // = 205
    print(assigned(0)); // = 205
    print(in_a_loop()); // = 205
    print(signed(0)); // = -3
    print(in_a_list(0)); // = 205
    print(in_an_option(0)); // = -1
    return 0;
}
"#;

/// Each function reads the same word through a name that has no written type.
const ROWS: &str = r#"fn read(g: array<array<u64>>) -> i64 {
    let r = g[0];
    let x = r[0];
    (x / 3 % 1000) as i64
}

fn read_own() -> i64 {
    let g: array<array<u64>> = [[18446744073709551615]];
    let r = g[0];
    let x = r[0];
    (x / 3 % 1000) as i64
}

fn read_three_deep() -> i64 {
    let g: array<array<array<u64>>> = [[[18446744073709551615]]];
    let q = g[0];
    let r = q[0];
    (r[0] / 3 % 1000) as i64
}

fn compared(g: array<array<u64>>) -> i64 {
    let r = g[0];
    if r[0] > 5 { return 1; }
    return 2;
}

fn other_name(g: array<array<u64>>) -> i64 {
    let q = g[0];
    let r = q;
    (r[0] / 3 % 1000) as i64
}

fn assigned(g: array<array<u64>>) -> i64 {
    let mut r = g[1];
    r = g[0];
    (r[0] >> 60) as i64
}

fn in_a_loop(g: array<array<u64>>) -> i64 {
    let r = g[0];
    let mut t: i64 = 0;
    for i in 0..2 { t = t + (r[i] / 3 % 1000) as i64; }
    t
}

fn signed() -> i64 {
    let g: array<array<i64>> = [[0 - 9]];
    let r = g[0];
    r[0] / 3
}

fn written(g: array<array<u64>>) -> i64 {
    let r: array<u64> = g[0];
    let x: u64 = r[0];
    ((x / 3 + g[0][0] / 3) % 1000) as i64
}

fn stored(g: array<array<u64>>) -> i64 {
    let mut r = g[0];
    r[1] = 8;
    g[0][1] as i64
}

fn main() -> i64 {
    let g: array<array<u64>> = [[18446744073709551615, 7], [5]];
    print(read(g)); // = 205
    print(read_own()); // = 205
    print(read_three_deep()); // = 205
    print(compared(g)); // = 1
    print(other_name(g)); // = 205
    print(assigned(g)); // = 15
    print(in_a_loop(g)); // = 207
    print(signed()); // = -3
    print(written(g)); // = 410
    print(stored(g)); // = 8
    return 0;
}
"#;

fn mindc(args: &[&str]) -> Output {
    Command::new(common::require_mindc())
        .args(args)
        .output()
        .expect("run mindc")
}

fn said(out: &Output) -> String {
    String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned()
}

/// Build `program` and run it, then ask each value once more in `mindc test`.
fn both(name: &str, program: &str, want: &[&str]) {
    let dir = common::scratch_dir(name);
    let path = dir.join("built.mind");
    std::fs::write(&path, program).expect("test program");
    let bin = dir.join("built.bin");
    let out = format!("--out={}", bin.display());
    let source = path.to_str().expect("path");
    let done = mindc(&[
        "build",
        "--backend",
        "mlir",
        "--emit=binary",
        "--no-cache",
        &out,
        source,
    ]);
    assert!(done.status.success(), "{}", said(&done));
    // `Vec`, `Vec<u64>` and a new `Vec` in one name are one type: the build has no word for them.
    assert!(
        !said(&done).contains("expected the type"),
        "{}",
        said(&done)
    );
    let ran = Command::new(&bin).output().expect("run the program");
    let text = String::from_utf8_lossy(&ran.stdout);
    let got: Vec<&str> = text.split_whitespace().collect();
    assert_eq!(got, want, "build");

    let as_test = program
        .lines()
        .map(|line| match line.split_once("); // = ") {
            Some((call, want)) => {
                format!("{}) == {want});", call.replacen("print(", "assert((", 1))
            }
            None => line.replace("fn main() -> i64 {", "#[test]\nfn values() {"),
        })
        .collect::<Vec<_>>()
        .join("\n")
        .replace("    return 0;\n}", "}");
    let path = dir.join("tested.mind");
    std::fs::write(&path, as_test).expect("test program");
    let done = mindc(&["test", path.to_str().expect("path")]);
    let text = said(&done);
    assert!(done.status.success(), "test: {text}");
    assert!(text.contains("1 passed"), "test: {text}");
    assert!(!text.contains("expected the type"), "test: {text}");
}

#[test]
fn a_new_vec_keeps_the_unsigned_element_of_the_other_way() {
    let want = ["205", "205", "205", "205", "-3", "205", "-1"];
    both("unsigned_vec_element", PROGRAM, &want);
}

#[test]
fn a_name_without_a_type_for_a_row_reads_unsigned_elements() {
    let want = [
        "205", "205", "205", "1", "205", "15", "207", "-3", "410", "8",
    ];
    both("unsigned_row", ROWS, &want);
}
