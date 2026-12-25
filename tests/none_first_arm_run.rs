// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare `None` arm is the variant `None`, also when it is not the last arm
//! (language.md, Patterns and match). It is never a binding.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "none_first_arm_run/refused.rs"]
mod refused;

use common::{require_mindc, scratch_dir};
use std::path::PathBuf;
use std::process::{Command, Output};

const TARGET: &str = "none_first_arm_run";

const GUARDED: &str = r#"
fn make(x: i64) -> Option<i64> {
    if x > 0 {
        return Some(x);
    }
    return None;
}

pub fn kat_captured_guarded(x: i64) -> i64 {
    let o = make(x);
    let f = |o; k: i64| -> i64 { match o { None if k > 5 => k, Some(v) => v, None => 1, } };
    return f(70) + f(2);
}

fn borrowed(o: &Option<i64>) -> i64 {
    return match o { None if true => 70, Some(v) => v, None => 1, };
}

pub fn kat_borrowed(x: i64) -> i64 {
    let o: Option<i64> = make(x);
    return borrowed(&o);
}

pub fn kat_guarded(x: i64) -> i64 {
    return match make(x) { None if x > -5 => 70, Some(v) => v, None => 80, };
}

pub fn kat_guarded_untyped(x: i64) -> i64 {
    let mut o = None;
    if x > 0 {
        o = Some(x);
    }
    let p = o;
    let f = |p; k: i64| -> i64 { match p { None if k > 5 => k, Some(v) => v, None => 1, } };
    return f(70) + match o { None if true => 100, Some(v) => v, None => 1, };
}

pub fn kat_guarded_reads_none(x: i64) -> i64 {
    let o: Option<i64> = match make(x) { None if x > -5 => None, Some(v) if v > 9 => None, Some(v) => Some(v + 1), None => Some(80), };
    return match o { Some(v) => v, None => 70, };
}

pub fn kat_guard_assigns(x: i64) -> i64 {
    let mut s: i64 = 0;
    return match make(x) { Some(v) => v, None if { s = 5; true } => s, None => 1, };
}
"#;

const RIGHT: &str = r#"
struct S { n: i64 }

struct Holder { held: Option<i64> }

type Found = Option<i64>;

trait Pick {
    fn pick(p: S, o: Option<i64>) -> i64
}

impl Pick for S {
    fn pick(p: S, o: Option<i64>) -> i64 {
        return match o { None => p.n, Some(v) => v, };
    }
}

fn make(x: i64) -> Option<i64> {
    if x > 0 {
        return Some(x);
    }
    return None;
}

pub fn kat_first(x: i64) -> i64 {
    return match make(x) { None => 70, Some(v) => v, };
}

pub fn kat_middle(x: i64) -> i64 {
    return match make(x) { Some(v) if v > 9 => 100, None => 200, Some(v) => v, };
}

pub fn kat_wild(x: i64) -> i64 {
    return match make(x) { None => 7, Some(_) => 8, };
}

pub fn kat_guard(x: i64) -> i64 {
    return match make(x) { None => 70, Some(v) if v > 9 => 1, Some(v) => v, };
}

pub fn kat_nested(x: i64) -> i64 {
    return match make(x) {
        None => 70,
        Some(v) => match make(v - 4) { None => v, Some(w) => w + 100, },
    };
}

pub fn kat_lines(x: i64) -> i64 {
    return match make(x) {
        // the empty case stands first
        None
            => 70,
        Some(v)
            => v,
    };
}

pub fn kat_closure(x: i64) -> i64 {
    let f = |x; k: i64| -> i64 { match make(x) { None => k, Some(v) => v, } };
    return f(70);
}

pub fn kat_captured(x: i64) -> i64 {
    let o: Option<i64> = make(x);
    let f = |o; k: i64| -> i64 { match o { None => k, Some(v) => v, } };
    return f(70);
}

pub fn kat_method(x: i64) -> i64 {
    let s: S = S { n: 70 };
    return s.pick(make(x));
}

pub fn kat_statement(x: i64) -> i64 {
    let o: Option<i64> = make(x);
    match o {
        None => return 3,
        _ => return 7,
    }
}

pub fn kat_binding(x: i64) -> i64 {
    return match make(x) { None => 70, rest => rest.unwrap() + 1, };
}

pub fn kat_guard_assigns_below(x: i64) -> i64 {
    let mut s: i64 = 0;
    return match make(x) { None => 70, Some(v) if { s = v + 1; v > 9 } => s, Some(v) => v, };
}

pub fn kat_tuple(x: i64) -> i64 {
    let mut o: Option<(i64, i64)> = None;
    if x > 0 {
        o = Some((x, 2));
    }
    return match o { None => 70, Some((a, b)) => a * b, };
}

pub fn kat_alias(x: i64) -> i64 {
    let o: Found = make(x);
    return match o { None => 70, Some(v) => v, };
}

pub fn kat_field(x: i64) -> i64 {
    let h: Holder = Holder { held: make(x) };
    return match h.held { None => 70, Some(v) => v, };
}
"#;

/// `None` is a variant of two enums: the arm is the one of the scrutinee.
const BESIDE: &str = r#"
enum Late { None, Other, Held(i64) }

pub fn kat_beside_an_enum(x: i64) -> i64 {
    let o: Option<i64> = Some(x);
    let e: Late = Late::Held(5);
    let a: i64 = match e { Late::None => 1, Late::Other => 2, Late::Held(n) => n, };
    return a + match o { None => 70, Some(v) => v, };
}
"#;

const EVALUATED: &str = r#"
fn guarded(o: Option<i64>) -> i64 {
    return match o { None if true => 70, Some(v) => v, None => 80, };
}

#[test]
fn a_guarded_none_is_the_variant() {
    assert(guarded(Some(4)) == 4);
    assert(guarded(None) == 70);
}

fn first(o: Option<i64>) -> i64 {
    return match o { None => 70, Some(v) => v, };
}

#[test]
fn a_none_above_is_the_variant() {
    assert(first(Some(4)) == 4);
    assert(first(None) == 70);
}
"#;

fn source(name: &str, src: &str) -> PathBuf {
    let path = scratch_dir(TARGET).join(format!("{name}.mind"));
    std::fs::write(&path, src).expect("write fixture");
    path
}

fn check(path: &PathBuf) -> Output {
    Command::new(require_mindc())
        .args(["check", "--no-fmt", path.to_str().unwrap()])
        .output()
        .expect("run mindc check")
}

/// Check `src`, build it with MLIR and compare each call `(function, argument, value)`.
fn assert_values(name: &str, src: &str, calls: &[(&str, i64, i64)]) {
    let src = source(name, src);
    let checked = check(&src);
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stdout)
    );
    let so = src.with_extension("so");
    let _ = std::fs::remove_file(&so);
    let built = Command::new(require_mindc())
        .args([src.to_str().unwrap(), "--emit-shared", so.to_str().unwrap()])
        .output()
        .expect("run mindc");
    if !common::gate::compiled(TARGET, &built) {
        return;
    }
    let mut py = format!("import ctypes\nlib = ctypes.CDLL(r'{}')\n", so.display());
    for (name, arg, _) in calls {
        py += &format!(
            "f = lib.{name}; f.restype = ctypes.c_int64; f.argtypes = [ctypes.c_int64]; print(f({arg}))\n"
        );
    }
    let out = Command::new("python3")
        .args(["-c", &py])
        .output()
        .expect("python3");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let printed = String::from_utf8_lossy(&out.stdout);
    let got: Vec<i64> = printed.lines().map(|l| l.parse().expect("i64")).collect();
    let want: Vec<i64> = calls.iter().map(|c| c.2).collect();
    assert_eq!(got, want, "{calls:?}");
}

/// The guard of a `None` arm runs for the value `None` only.
#[test]
fn a_guarded_none_arm_is_the_variant() {
    let calls = [
        ("kat_captured_guarded", 4, 8),
        ("kat_captured_guarded", 0, 71),
        ("kat_borrowed", 4, 4),
        ("kat_borrowed", 0, 70),
        ("kat_guarded", 4, 4),
        ("kat_guarded", 0, 70),
        ("kat_guarded", -9, 80),
        ("kat_guarded_untyped", 4, 8),
        ("kat_guarded_untyped", 0, 170),
        ("kat_guarded_reads_none", 4, 5),
        ("kat_guarded_reads_none", 0, 70),
        ("kat_guarded_reads_none", 11, 70),
        ("kat_guarded_reads_none", -9, 80),
        ("kat_guard_assigns", 4, 4),
        ("kat_guard_assigns", 0, 5),
    ];
    assert_values("guarded", GUARDED, &calls);
}

#[test]
fn a_none_arm_above_the_last_is_the_variant() {
    let calls = [
        ("kat_first", 4, 4),
        ("kat_first", 0, 70),
        ("kat_middle", 11, 100),
        ("kat_middle", 0, 200),
        ("kat_middle", 4, 4),
        ("kat_wild", 4, 8),
        ("kat_wild", 0, 7),
        ("kat_guard", 4, 4),
        ("kat_guard", 0, 70),
        ("kat_guard", 11, 1),
        ("kat_nested", 0, 70),
        ("kat_nested", 4, 4),
        ("kat_nested", 6, 102),
        ("kat_lines", 4, 4),
        ("kat_lines", 0, 70),
        ("kat_closure", 4, 4),
        ("kat_closure", 0, 70),
        ("kat_captured", 4, 4),
        ("kat_captured", 0, 70),
        ("kat_method", 4, 4),
        ("kat_method", 0, 70),
        ("kat_statement", 4, 7),
        ("kat_statement", 0, 3),
        ("kat_binding", 4, 5),
        ("kat_binding", 0, 70),
        ("kat_guard_assigns_below", 11, 12),
        ("kat_guard_assigns_below", 4, 4),
        ("kat_guard_assigns_below", 0, 70),
        ("kat_tuple", 4, 8),
        ("kat_tuple", 0, 70),
        ("kat_alias", 4, 4),
        ("kat_alias", 0, 70),
        ("kat_field", 4, 4),
        ("kat_field", 0, 70),
    ];
    assert_values("right", RIGHT, &calls);
    assert_values("beside", BESIDE, &[("kat_beside_an_enum", 4, 9)]);
}

/// The tree evaluator takes the same arm.
#[test]
fn the_evaluator_takes_the_same_arm() {
    let src = source("evaluated", EVALUATED);
    let out = Command::new(require_mindc())
        .args(["test", src.to_str().unwrap()])
        .output()
        .expect("run mindc test");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text.contains("2 passed"), "{text}");
}

/// The native back end has no `Option` in this release: it says so, for a `None` arm in every
/// place, and gives no artifact with another value.
#[test]
fn the_native_back_end_refuses_or_agrees() {
    let bodies = [
        ("native_first", "None => 0, Some(x) => x,"),
        (
            "native_guarded",
            "None if true => 0, Some(x) => x, None => 1,",
        ),
        ("native_last", "Some(x) => x, None => 0,"),
    ];
    for (name, arms) in bodies {
        let dir = scratch_dir(TARGET).join(name);
        std::fs::create_dir_all(dir.join("src")).expect("project folder");
        let manifest = "[package]\nname = \"p\"\nversion = \"1.0.0\"\nedition = \"2026\"\n";
        std::fs::write(dir.join("Mind.toml"), manifest).expect("write manifest");
        let main = format!(
            "fn main() -> i64 {{\n    let o: Option<i64> = Some(4);\n    return match o {{ {arms} }};\n}}\n"
        );
        std::fs::write(dir.join("src/main.mind"), main).expect("write main");
        let out = dir.join("out");
        let _ = std::fs::remove_file(&out);
        let built = Command::new(require_mindc())
            .args([
                "build",
                "--backend",
                "native",
                "--release",
                "--emit=binary",
                "--no-cache",
            ])
            .arg(format!("--out={}", out.display()))
            .current_dir(&dir)
            .output()
            .expect("run mindc build");
        let text = String::from_utf8_lossy(&built.stderr);
        assert!(!text.contains("panicked"), "{name}:\n{text}");
        if built.status.success() {
            let ran = Command::new(&out).status().expect("run the program");
            assert_eq!(ran.code(), Some(4), "{name}");
        } else {
            assert!(text.contains("lane."), "{name} names no reason:\n{text}");
            assert!(!out.exists(), "{name} left an artifact");
        }
    }
}
