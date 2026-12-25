// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! #267 Phase 1: a call of a closure-bound name where the name is bound again is
//! refused (E2600, or E2012 and E2037 at the place of the call or the assignment) by both `mindc check` and the compile path. The direct call
//! rewrite goes by name, so an `f(x)` where `let f = <other>` is in force must
//! never reach lowering. A second binding with no call in its scope builds.

#[cfg(feature = "mlir-build")]
mod common;

use std::path::Path;
use std::process::{Command, Output};

fn mindc(args: &[&str], dir: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

fn text(out: &Output) -> String {
    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    s
}

/// (check output, check rc, emit-ir output, emit-ir rc) for `src`.
fn run(src: &str) -> (String, Option<i32>, String, Option<i32>) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("f.mind"), src).expect("write f.mind");
    let check = mindc(&["check", "f.mind", "--no-fmt"], dir.path());
    let ir = mindc(&["f.mind", "--emit-ir"], dir.path());
    (
        text(&check),
        check.status.code(),
        text(&ir),
        ir.status.code(),
    )
}

fn assert_refused(src: &str) {
    let (check, check_rc, ir, ir_rc) = run(src);
    let named = |t: &str| {
        ["E2600", "E2012", "E2037"]
            .iter()
            .any(|code| t.contains(code))
    };
    assert!(
        check_rc != Some(0) && named(&check),
        "check must refuse the call by its code (rc {check_rc:?}): {check}"
    );
    assert!(
        ir_rc == Some(1) && named(&ir),
        "the compile path must refuse the call by its code and rc 1 (rc {ir_rc:?}): {ir}"
    );
}

#[test]
fn closure_name_rebound_by_let_is_refused() {
    assert_refused(
        "pub fn noraw(a: i64) -> i64 {\n\
         \x20   let k: i64 = 10\n\
         \x20   let f = |k; x: i64| -> i64 { x + k }\n\
         \x20   let f = a\n\
         \x20   return f(0)\n\
         }\n",
    );
}

#[test]
fn closure_name_rebound_in_a_nested_block_is_refused() {
    assert_refused(
        "pub fn nested(a: i64) -> i64 {\n\
         \x20   let k: i64 = 10\n\
         \x20   let f = |k; x: i64| -> i64 { x + k }\n\
         \x20   if a > 0 {\n\
         \x20       let f = a\n\
         \x20       return f(0)\n\
         \x20   }\n\
         \x20   return 0\n\
         }\n",
    );
}

/// A fn with the closure `f` (its argument plus 10) and `body` after it.
fn with_closure(name: &str, body: &str) -> String {
    let head = "let k: i64 = 10\n    let f = |k; x: i64| -> i64 { x + k }";
    format!("pub fn {name}(a: i64) -> i64 {{\n    {head}\n    {body}\n}}\n")
}

#[test]
fn a_call_in_the_scope_of_a_second_binding_is_refused() {
    for body in [
        "let r: i64 = f(1)\n    let f = a\n    return r + f(0)",
        "let mut r: i64 = 0\n    for f in 0..3 {\n        r = r + f(1)\n    }\n    return r",
        "return match a { 0 => 1, f => f(1) }",
        "let (f, g) = (a, 2)\n    return f(g)",
        "let mut r: i64 = 0\n    if a > 0 {\n        let f = a\n        if a > 1 {\n            r = f(1)\n        }\n    }\n    return r",
        "let mut r: i64 = 0\n    let mut i: i64 = 0\n    while i < 3 {\n        r = r + f(i)\n        f = a\n        i = i + 1\n    }\n    return r",
    ] {
        if in_this_profile(body) {
            assert_refused(&with_closure("bad", body));
        }
    }
}

/// `while` is a `std-surface` form: the low-level profile refuses a body that has one.
fn in_this_profile(body: &str) -> bool {
    cfg!(feature = "std-surface") || !body.contains("while ")
}

/// (body after the closure, value for `a` = 7): the second binding is not in force at any call.
const RIGHT: [(&str, i32); 8] = [
    ("let r: i64 = f(1)\n    let f = r + 2\n    return f", 13),
    ("let f = f(1)\n    return f", 11),
    (
        "let mut r: i64 = 0\n    if a > 0 {\n        let f = 5\n        r = f\n    }\n    return r + f(1)",
        16,
    ),
    (
        "let mut r: i64 = 0\n    if a > 100 {\n        let f = 5\n        r = f\n    } else {\n        r = f(1)\n    }\n    return r",
        11,
    ),
    (
        "let mut r: i64 = 0\n    for f in 0..4 {\n        r = r + f\n    }\n    return r + f(1)",
        17,
    ),
    (
        "let r: i64 = match a { 3 => 1, f => f + 1 }\n    return r + f(1)",
        19,
    ),
    (
        "let mut r: i64 = 0\n    let mut i: i64 = 0\n    while i < 3 {\n        r = r + f(i)\n        let f = 5\n        i = i + 1\n    }\n    return r",
        33,
    ),
    (
        "let mut r: i64 = 0\n    if a > 0 {\n        let (f, g) = (5, 6)\n        r = f + g\n    }\n    return r + f(1)",
        22,
    ),
];

#[test]
fn a_second_binding_with_no_call_in_its_scope_is_accepted() {
    for (body, _) in RIGHT {
        if in_this_profile(body) {
            assert_accepted(&with_closure("ok", body));
        }
    }
}

/// The values of 0.10.6.
#[cfg(feature = "mlir-build")]
#[test]
fn a_second_binding_with_no_call_in_its_scope_keeps_its_value() {
    let bin = std::path::PathBuf::from(env!("CARGO_BIN_EXE_mindc"));
    let missing = |tool: &str| Command::new(tool).arg("--version").output().is_err();
    if ["mlir-opt", "mlir-translate", "clang"]
        .into_iter()
        .any(missing)
    {
        common::gate::skipped("closure_rebind_refused", "MLIR tools are not installed");
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    for (i, (body, want)) in RIGHT.into_iter().enumerate() {
        let src = with_closure("value", body) + "fn main() -> i64 {\n    return value(7)\n}\n";
        std::fs::write(dir.path().join("f.mind"), src).expect("write f.mind");
        let program = dir.path().join(format!("p{i}"));
        let out = Command::new(&bin)
            .args(["build", "f.mind", "--backend", "mlir", "--out"])
            .arg(&program)
            .current_dir(dir.path())
            .output()
            .expect("spawn mindc");
        assert_eq!(out.status.code(), Some(0), "{body}: {}", text(&out));
        let code = Command::new(&program).status().expect("run").code();
        assert_eq!(code, Some(want), "{body}");
    }
}

#[test]
fn closure_with_an_unrelated_later_let_is_accepted() {
    assert_accepted(&with_closure("ok", "let g = a\n    return f(g)"));
}

fn assert_accepted(src: &str) {
    let (check, check_rc, ir, ir_rc) = run(src);
    assert!(
        !check.contains("error[") && !check.contains("E2600"),
        "{src}{check}"
    );
    assert_eq!(check_rc, Some(0), "{src}must pass check: {check}");
    if cfg!(feature = "std-surface") {
        assert_eq!(ir_rc, Some(0), "{src}must compile: {ir}");
    } else {
        // Without std-surface a closure environment does not lower: the build refuses the control.
        assert!(ir_rc.is_some_and(|rc| rc != 0), "{ir}");
    }
}
