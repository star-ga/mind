// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `vec_get` of `std.vec` gives the element with the element type of its `Vec`: an element of a
//! `Vec<u64>` or a `Vec<usize>` divides, shifts, compares and prints as an unsigned number, in a
//! build and in `mindc test`. Every other element keeps its value.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Each line with the mark `// = N` prints N. The word that is pushed first has all 64 bits set.
/// `T` stands for the element type.
const WIDE: &str = r#"import std.vec;
import std.vec as sv;

type Words = Vec<T>;
type Word = T;

struct Bag {
    items: Vec<T>,
}

enum Holder {
    Full(Vec<T>),
    Empty,
}

fn b(x: bool) -> i64 {
    if x { 1 } else { 0 }
}

fn top() -> i64 {
    0 - 1
}

fn made() -> Vec<T> {
    let e: Vec<T> = vec_new();
    vec_push(vec_push(e, top()), 7)
}

fn of_param(w: Vec<T>) -> i64 {
    (vec_get(w, 0) / vec_get(w, 1)) as i64
}

fn of_borrow(w: &Vec<T>) -> i64 {
    (vec_get(w, 0) >> 1) as i64
}

fn of_alias(w: Words) -> i64 {
    (vec_get(w, 0) % 7) as i64
}

fn of_element_alias(w: Vec<Word>) -> i64 {
    (vec_get(w, 0) / 3) as i64
}

fn of_bag(g: Bag) -> i64 {
    (vec_get(g.items, 0) / 3) as i64
}

fn handed(w: Vec<T>) -> T {
    vec_get(w, 0)
}

fn as_signed(w: Vec<T>) -> i64 {
    vec_get(w, 0)
}

fn held(h: Holder) -> i64 {
    match h {
        Holder.Full(w) => (vec_get(w, 0) % 7) as i64,
        Holder.Empty => 0,
    }
}

fn main() -> i64 {
    let e: Vec<T> = vec_new();
    let w = vec_push(vec_push(e, top()), 7);
    print(b(vec_get(w, 0) < vec_get(w, 1))); // = 0
    print(b(vec_get(w, 0) <= 5)); // = 0
    print(b(vec_get(w, 0) >= vec_get(w, 1))); // = 1
    print(b(vec_get(w, 0) > 5)); // = 1
    print(b(5 < vec_get(w, 0))); // = 1
    print((vec_get(w, 0) / vec_get(w, 1)) as i64); // = 2635249153387078802
    print((vec_get(w, 0) % vec_get(w, 1)) as i64); // = 1
    print((vec_get(w, 0) >> 1) as i64); // = 9223372036854775807
    print((vec_get(w, 0) / 3) as i64); // = 6148914691236517205
    print((vec_get(w, 1) / vec_get(w, 0)) as i64); // = 0
    print(((vec_get(w, 0)) / 3) as i64); // = 6148914691236517205
    print(vec_get(w, 0)); // = 18446744073709551615
    print(b(vec_get(w, 0) == 18446744073709551615)); // = 1
    print(b(vec_get(w, 0) as f64 > 1.0)); // = 1
    print(match vec_get(w, 0) { 18446744073709551615 => 7, _ => 0 }); // = 7
    let x = vec_get(w, 0);
    print((x / 3) as i64); // = 6148914691236517205
    let mut c: T = vec_get(w, 0);
    c >>= 1;
    print(c as i64); // = 9223372036854775807
    let mut d: T = 70;
    d /= vec_get(w, 0);
    print(d as i64); // = 0
    let s: i64 = vec_get(w, 0);
    print(s); // = -1
    print(vec_get(w, 1) / 2); // = 3
    print((sv.vec_get(w, 0) >> 1) as i64); // = 9223372036854775807
    print((vec_get(made(), 0) / 3) as i64); // = 6148914691236517205
    print((vec_get(vec_push(w, 9), 0) / 3) as i64); // = 6148914691236517205
    print(of_param(w)); // = 2635249153387078802
    print(of_borrow(&w)); // = 9223372036854775807
    print(of_alias(w)); // = 1
    print(of_element_alias(w)); // = 6148914691236517205
    let g: Bag = Bag { items: w };
    print((vec_get(g.items, 0) / 3) as i64); // = 6148914691236517205
    print(of_bag(g)); // = 6148914691236517205
    print((handed(w) >> 1) as i64); // = 9223372036854775807
    print(as_signed(w)); // = -1
    print(held(Holder.Full(w))); // = 1
    let bare: Vec = w;
    print((vec_get(bare, 0) / 3) as i64); // = 6148914691236517205
    let mut later = vec_new();
    later = vec_push(w, 3);
    print((vec_get(later, 0) / 3) as i64); // = 6148914691236517205
    let pair = (1, w);
    print((vec_get(pair.1, 0) / 3) as i64); // = 6148914691236517205
    let (q, n) = (w, 1);
    print((vec_get(q, 0) / 3) as i64); // = 6148914691236517205
    let either = if top() < 0 { w } else { made() };
    print((vec_get(either, 0) / 3) as i64); // = 6148914691236517205
    let mut left: i64 = 2;
    while b(vec_get(w, 0) > 5) == left - 1 {
        left = left - 1;
    }
    print(left); // = 1
    let mut direct: Vec<T> = vec_new();
    direct = vec_push(direct, 18446744073709551615);
    direct = vec_push(direct, 1);
    let _ = vec_set(direct, 1, 18446744073709551614);
    print(b(vec_get(direct, 0) == 18446744073709551615)); // = 1
    print((vec_get(direct, 1) / 3) as i64); // = 6148914691236517204
    return 0;
}
"#;

/// The forms that only a build runs: methods, a loop over a `Vec` and `vec_get` of an `array`.
/// `get` is the element, `push` keeps the element type, another method is `vec_<name>`.
const METHODS: &str = r#"import std.vec;

struct R {
    q: u64,
}

fn vec_total(v: Vec) -> u64 {
    vec_get(v, 0) as u64
}

fn vec_small(v: Vec) -> u8 {
    200 as u8
}

fn vec_rec(v: Vec) -> R {
    R { q: vec_get(v, 0) as u64 }
}

fn main() -> i64 {
    let e: Vec<u64> = vec_new();
    let w = vec_push(e, 0 - 1);
    print((w.get(0) >> 1) as i64); // = 9223372036854775807
    let t = w.push(1);
    print((vec_get(t, 0) / 3) as i64); // = 6148914691236517205
    print((w.total() / 3) as i64); // = 6148914691236517205
    print((w.small() + w.small()) as i64); // = 144
    print((w.rec().q / 3) as i64); // = 6148914691236517205
    let d: Vec<u64> = vec_push(vec_new(), 0 - 1);
    print((d.small() + d.small()) as i64); // = 144
    print((d.rec().q / 3) as i64); // = 6148914691236517205
    print(w.len()); // = 2
    let mut sum: i64 = 0;
    for y in vec_push(e, 0 - 1) {
        sum = (y / 3) as i64;
    }
    print(sum); // = 6148914691236517205
    let k: array<u64> = [18446744073709551615, 7];
    print((vec_get(k, 0) / 3) as i64); // = 6148914691236517205
    return 0;
}
"#;

/// Elements that are not of an unsigned 64-bit type, and functions that are not `std.vec`.
const OTHER: &str = r#"import std.vec;

fn low() -> i64 {
    0 - 9
}

fn signed_after_unsigned(w: Vec<u64>) -> i64 {
    if vec_len(w) > 0 {
        let e: Vec<i64> = vec_new();
        let w = vec_push(e, low());
        return vec_get(w, 0) / 2;
    }
    return 0;
}

fn main() -> i64 {
    let es: Vec<i64> = vec_new();
    let s = vec_push(es, low());
    print(vec_get(s, 0) / 2); // = -4
    print(vec_get(s, 0) % 2); // = -1
    print(vec_get(s, 0) >> 1); // = -5
    print(vec_get(s, 0)); // = -9
    let e32: Vec<i32> = vec_new();
    print(vec_get(vec_push(e32, low()), 0) / 2); // = -4
    let eu: Vec<u32> = vec_new();
    let u = vec_push(eu, 4294967295);
    print(vec_get(u, 0) / 3); // = 1431655765
    print(vec_get(u, 0) + 1); // = 4294967296
    let e8: Vec<u8> = vec_new();
    let o = vec_push(vec_push(e8, 200), 100);
    print(vec_get(o, 0) + vec_get(o, 1)); // = 300
    print((vec_get(o, 0) as i64) + vec_get(o, 1)); // = 300
    let ew: Vec<u64> = vec_new();
    let w = vec_push(ew, 8);
    print(vec_get(w, 0) / 2); // = 4
    print(vec_get(w, 0) + 1); // = 9
    print(signed_after_unsigned(w)); // = -4
    let n: Vec = vec_new();
    print(vec_get(vec_push(n, low()), 0) / 2); // = -4
    return 0;
}
"#;

/// A function of the program with the same name is another function.
const OWN: &str = r#"import std.vec;

fn vec_get(v: Vec<u64>, i: i64) -> i64 {
    return 0 - 9 + i;
}

fn main() -> i64 {
    let e: Vec<u64> = vec_new();
    print(vec_get(vec_push(e, 5), 0) / 2); // = -4
    return 0;
}
"#;

fn write(name: &str, source: &str) -> PathBuf {
    let dir = common::scratch_dir(&format!("vec_value_{name}"));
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

/// The value and the number of a line `print(value); // = number`.
fn marked(line: &str) -> Option<(&str, &str)> {
    let (code, want) = line.split_once("// = ")?;
    let of = code.trim().strip_prefix("print(")?.strip_suffix(");")?;
    Some((of, want))
}

/// The numbers that `source` prints in a build.
fn built(name: &str, source: &str) {
    let want: Vec<&str> = source.lines().filter_map(marked).map(|(_, v)| v).collect();
    assert!(!want.is_empty());
    let path = write(name, source);
    let bin = path.with_extension("bin");
    let out_arg = format!("--out={}", bin.display());
    let built = mindc(
        &[
            "build",
            "--backend",
            "mlir",
            "--emit=binary",
            "--no-cache",
            &out_arg,
        ],
        &path,
    );
    assert!(built.status.success(), "{}", said(&built));
    let ran = Command::new(&bin).output().expect("run the program");
    let got = String::from_utf8_lossy(&ran.stdout);
    assert_eq!(got.split_whitespace().collect::<Vec<_>>(), want, "build");
}

/// [`built`], and the same numbers asserted by `mindc test`.
fn both_engines(name: &str, source: &str) {
    built(name, source);
    // The body of `main`, each `print` as an assertion of its value.
    let as_test = source
        .lines()
        .map(|line| match marked(line) {
            Some((of, want)) => format!("    assert(({of}) == {want});"),
            None => line.replace("fn main() -> i64 {", "#[test]\nfn values() {"),
        })
        .collect::<Vec<_>>()
        .join("\n")
        .replace("    return 0;\n}", "}");
    let tested = mindc(&["test"], &write(&format!("{name}_test"), &as_test));
    let text = said(&tested);
    assert!(tested.status.success(), "test: {text}");
    assert!(text.contains("1 passed"), "test: {text}");
}

#[test]
fn an_element_of_a_u64_vec_is_unsigned() {
    both_engines("u64", &WIDE.replace('T', "u64"));
}

#[test]
fn an_element_of_a_usize_vec_is_unsigned() {
    both_engines("usize", &WIDE.replace('T', "usize"));
}

#[test]
fn a_method_of_a_u64_vec_keeps_the_element_type() {
    built("methods", METHODS);
}

/// A shared library of one file is emitted without the module table of a project.
#[test]
fn an_exported_function_reads_the_same_element() {
    let source = "import std.vec;\n\npub fn third() -> i64 {\n    let e: Vec<u64> = vec_new();\n    let w = vec_push(e, 0 - 1);\n    (vec_get(w, 0) / 3) as i64\n}\n";
    let path = write("shared", source);
    let library = path.with_extension("so");
    let out = Command::new(common::require_mindc())
        .arg(&path)
        .arg("--emit-shared")
        .arg(&library)
        .output()
        .expect("run mindc");
    assert!(out.status.success(), "{}", said(&out));
    // SAFETY: the library is the one built above; `third` takes nothing and gives an `i64`.
    let value = unsafe {
        let loaded = libloading::Library::new(&library).expect("load the library");
        let third: libloading::Symbol<unsafe extern "C" fn() -> i64> =
            loaded.get(b"third").expect("the export");
        third()
    };
    assert_eq!(value, 6148914691236517205);
}

#[test]
fn every_other_element_keeps_its_value() {
    both_engines("other", OTHER);
}

#[test]
fn a_function_of_the_program_with_that_name_is_not_meant() {
    both_engines("own", OWN);
}
