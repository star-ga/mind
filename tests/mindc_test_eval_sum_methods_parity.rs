// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc test` and the compiled build agree on the `Result` / `Option`
//! methods of the stdlib table (`is_ok`, `is_err`, `is_some`, `is_none`,
//! `unwrap`, `unwrap_or`), on `.push(x)` and `.length` of an `array<T>` handle,
//! and on the stores a callee makes through `&mut [T]` into a caller's
//! `array<T>` literal.
//!
//! **Sum methods.** Under `mindc test` each method stopped at
//! `unknown method .is_err()`. The compiled build lowered a zero-arg method on
//! a receiver it could not type to the constant 0, so `v(0).is_err()` was false
//! in the artifact: a silent wrong value. Both legs now test the variant tag of
//! a receiver whose type is a declared `Result<..>` / `Option<..>`.
//!
//! **Array push.** A `vec_zeroed` buffer held by an `array<T>` slot is the
//! std.vec handle; `.push(x)` grows it in place, so an alias taken before the
//! push reads the grown array. Under `mindc test` it stopped at
//! `unknown method .push()`.
//!
//! Each case is ONE program with a `fn score() -> i64`. The interpreter leg runs
//! it under `mindc test` with the expected score, and with a WRONG score that
//! must fail. The native leg builds it on the MLIR backend with
//! `fn main() -> i64 { return score(); }` and reads the exit status. A program
//! that calls `unwrap()` on an `Err` must fail on both legs.
//!
//! Gate: `cargo test --release --no-default-features
//!        --features mlir-build,std-surface,cross-module-imports
//!        --test mindc_test_eval_sum_methods_parity`

#![cfg(feature = "std-surface")]

mod common;

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

/// The `Result` rows of the table; the repro shape `Result<(), str>` included.
const RESULT_METHODS: &str = r#"
fn v(x: i64) -> Result<i64, i64> {
    if x > 0 {
        return Ok(x * 2);
    }
    return Err(x + 7);
}

fn validate(x: i64) -> Result<(), str> {
    if x < 0 {
        return Err("negative");
    }
    return Ok(());
}

fn score() -> i64 {
    let mut s: i64 = 0;
    if v(3).is_ok() {
        s = s + 1;
    }
    if v(0).is_err() {
        s = s + 2;
    }
    if v(0).is_ok() {
        s = s + 100;
    }
    if v(3).is_err() {
        s = s + 100;
    }
    if validate(-1).is_err() {
        s = s + 4;
    }
    if validate(1).is_ok() {
        s = s + 8;
    }
    let r: Result<i64, i64> = v(5);
    s = s + r.unwrap() * 3;
    s = s + v(0).unwrap_or(40);
    s = s + v(4).unwrap_or(40);
    return s;
}
"#;

/// The `Option` rows of the table.
const OPTION_METHODS: &str = r#"
fn find(x: i64) -> Option<i64> {
    if x > 0 {
        return Some(x + 1);
    }
    return None;
}

fn score() -> i64 {
    let mut s: i64 = 0;
    if find(1).is_some() {
        s = s + 1;
    }
    if find(0).is_none() {
        s = s + 2;
    }
    if find(0).is_some() {
        s = s + 100;
    }
    if find(1).is_none() {
        s = s + 100;
    }
    let o: Option<i64> = find(4);
    s = s + o.unwrap() * 2;
    s = s + find(0).unwrap_or(30);
    s = s + find(6).unwrap_or(30);
    return s;
}
"#;

/// `unwrap()` on an `Err` stops the program; it never yields a value.
const UNWRAP_ON_ERR: &str = r#"
fn v(x: i64) -> Result<i64, i64> {
    if x > 0 {
        return Ok(x);
    }
    return Err(9);
}

fn score() -> i64 {
    return v(0).unwrap() + 1;
}
"#;

/// `.push` grows the handle in place: the alias `c` taken between the two
/// pushes reads both.
const ARRAY_PUSH: &str = r#"
fn score() -> i64 {
    let mut a: array<i64> = ZEROED(2);
    a.push(5);
    let c: array<i64> = a;
    a.push(9);
    return (a.len() as i64) * 10 + a[2] + c[3] * 2 + (c.len() as i64);
}
"#;

/// Row 209: `.length` is the field form of an `array<T>` length, which the
/// compiled build lowers to `vec_len`. An alias taken before the push reads the
/// grown run (the reproducer of the cross-engine fuzz row 209, scaled to an
/// exit status). Under `mindc test` it stopped at `unknown field .length`.
const ARRAY_LENGTH_FIELD: &str = r#"
fn score() -> i64 {
    let xs: array<i64> = [1, 2, 3, 4];
    let view = xs;
    xs.push(6);
    return view.length * 20 + xs.length * 10 + view[0] + view[4];
}
"#;

/// Row 219: a callee's stores through a `&mut [T]` parameter reach the
/// caller's `array<T>` literal (an explicit `&mut a` and a bare `c`), and a
/// copy of the handle aliases it.
const LITERAL_ARRAY_WRITE_BACK: &str = r#"
fn fill(xs: &mut [i64]) -> i64 {
    xs[0] = 5;
    xs[1] = 6;
    return xs.len() as i64;
}

fn bump(xs: &mut [i64]) -> i64 {
    xs[1] = xs[1] + 4;
    return 0;
}

fn score() -> i64 {
    let mut a: array<i64> = [1, 2];
    let n: i64 = fill(&mut a);
    let mut c: array<i64> = [0, 0, 0];
    let z: i64 = bump(c);
    let d: array<i64> = a;
    a[0] = 9;
    return a[0] * 10 + a[1] + n * 3 + c[1] * 7 + d[0] + z;
}
"#;

/// Replace each `ZEROED(n)` with `with(n)`.
fn expand_zeroed(program: &str, with: impl Fn(usize) -> String) -> String {
    let mut out = String::new();
    let mut rest = program;
    while let Some(at) = rest.find("ZEROED(") {
        out.push_str(&rest[..at]);
        let after = &rest[at + "ZEROED(".len()..];
        let close = after.find(')').expect("ZEROED( closes");
        let n: usize = after[..close].parse().expect("ZEROED(n) takes a count");
        out.push_str(&with(n));
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    out
}

fn scratch(label: &str) -> PathBuf {
    let dir = common::scratch_dir("mindc_test_eval_sum_methods_parity").join(label);
    fs::create_dir_all(&dir).expect("create case dir");
    dir
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// Run `mindc test` on `program` (`ZEROED(n)` as `vec_zeroed(n)`) plus a
/// `parity` test asserting `score() == expected`.
fn mindc_test(stem: &str, program: &str, expected: i64) -> (i32, String) {
    let path = scratch(&format!("{stem}-expect{expected}")).join(format!("{stem}.mind"));
    let src = format!(
        "{}\n#[test]\nfn parity() {{\n    let got: i64 = score();\n    \
         assert got == {expected}, \"score\";\n}}\n",
        expand_zeroed(program, |n| format!("vec_zeroed({n})"))
    );
    fs::write(&path, src).expect("write test source");
    let out = Command::new(common::require_mindc())
        .arg("test")
        .arg(&path)
        .output()
        .expect("spawn mindc test");
    (out.status.code().unwrap_or(-1), text(&out))
}

/// Build `program` (`ZEROED(n)` as `n` zero literals) with a `main` returning
/// `score()` and run it; `None` when the MLIR toolchain is a coded skip.
fn run_native(stem: &str, program: &str) -> Option<Output> {
    let dir = scratch(&format!("{stem}-native"));
    fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let manifest = format!(
        "[package]\nname = \"{stem}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n"
    );
    fs::write(dir.join("Mind.toml"), manifest).expect("write manifest");
    let body = expand_zeroed(program, |n| format!("[{}]", vec!["0"; n].join(", ")));
    let entry = format!("{body}\nfn main() -> i64 {{\n    return score();\n}}\n");
    fs::write(dir.join("main.mind"), entry).expect("write entry");
    let built = common::run_build_captured(&common::require_mindc(), &dir, &[]);
    let target = format!("mindc_test_eval_sum_methods_parity::{stem}");
    if !common::gate::compiled(&target, &built) {
        return None;
    }
    let artifact = common::reported_artifact(&built);
    Some(
        Command::new(&artifact)
            .output()
            .unwrap_or_else(|e| panic!("run {}: {e}", artifact.display())),
    )
}

/// Both legs give `expected`; a wrong expected score fails the interpreter leg.
fn assert_parity(stem: &str, program: &str, expected: i64) {
    let (code, out) = mindc_test(stem, program, expected);
    assert_eq!(
        code, 0,
        "mindc test must pass with score {expected}:\n{out}"
    );
    assert!(
        out.contains(&format!("test {stem}::parity ... ok")) && out.contains("1 passed; 0 failed"),
        "expected the parity test to run and pass:\n{out}"
    );
    let (code, out) = mindc_test(stem, program, expected + 1);
    assert_ne!(code, 0, "a wrong expected score must fail:\n{out}");
    assert!(
        out.contains(&format!("test {stem}::parity ... FAILED")),
        "expected the wrong-score control to fail its assert:\n{out}"
    );
    assert!((0..256).contains(&expected), "an exit status holds 0..=255");
    if let Some(ran) = run_native(stem, program) {
        assert_eq!(
            ran.status.code(),
            Some(expected as i32),
            "the compiled {stem} program must exit with score {expected}:\n{}",
            text(&ran)
        );
    }
}

#[test]
fn result_methods_agree_with_the_compiled_build() {
    assert_parity("result_methods", RESULT_METHODS, 93);
}

#[test]
fn option_methods_agree_with_the_compiled_build() {
    assert_parity("option_methods", OPTION_METHODS, 50);
}

/// The four conformance programs whose bytes row 209 moved (class `method` of
/// `tests/fixtures/strlit_unchanged_rebless.tsv`) return the value that the language
/// gives. Before, `is_some()` and `is_ok()` were the constant 0 in the build, so the
/// first two returned 0, and the build refused the other two.
#[test]
fn the_programs_with_moved_bytes_return_the_value_of_the_language() {
    for (name, want) in [
        ("option_some", 3),
        ("result_ok", 3),
        ("option_none", 7),
        ("result_err", 7),
    ] {
        let path = format!(
            "{}/tests/lang_conformance/types/{name}.mind",
            env!("CARGO_MANIFEST_DIR")
        );
        let src = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        assert!(
            common::legs::calls_sum_method(&src),
            "{name}: no table method"
        );
        let ran = common::legs::mlir_exit("mindc_test_eval_sum_methods_parity", name, &src);
        if let Some(code) = ran {
            assert_eq!(code, want, "{name}: the value of the compiled program");
        }
    }
    assert!(!common::legs::calls_sum_method(
        "fn main() -> i64 { return 0; }"
    ));
}

#[test]
fn unwrap_on_err_stops_both_legs() {
    let (code, out) = mindc_test("unwrap_err", UNWRAP_ON_ERR, 10);
    assert_ne!(code, 0, "unwrap() on Err must fail the test:\n{out}");
    assert!(
        out.contains("test unwrap_err::parity ... FAILED")
            && out.contains("called `unwrap()` on a `Err` value"),
        "expected the failure to name unwrap on Err:\n{out}"
    );
    if let Some(ran) = run_native("unwrap_err", UNWRAP_ON_ERR) {
        // The assert trap ends in abort(): a signal, never an exit status.
        assert!(
            ran.status.code().is_none() && String::from_utf8_lossy(&ran.stderr).contains("unwrap"),
            "the compiled unwrap() on Err must trap, got {:?}:\n{}",
            ran.status,
            text(&ran)
        );
    }
}

#[test]
fn array_push_grows_the_handle_in_place() {
    assert_parity("array_push", ARRAY_PUSH, 67);
}

#[test]
fn array_length_field_agrees_with_the_compiled_build() {
    assert_parity("length_field", ARRAY_LENGTH_FIELD, 157);
}

#[test]
fn literal_array_writes_through_mut_slice_reach_the_caller() {
    assert_parity("literal_write_back", LITERAL_ARRAY_WRITE_BACK, 139);
}

/// The argument of `unwrap_or` is evaluated once, after the receiver and before the match, also
/// when the receiver holds a value; no other table method has an argument to evaluate.
#[test]
fn an_unwrap_or_argument_is_evaluated_once_in_the_caller() {
    let pre = "fn v(x: i64) -> Result<i64, i64> { if x > 0 { return Ok(x); } return Err(7); }\n\
        fn w(xs: &mut [i64]) -> Option<i64> { xs[0] = xs[0] * 10; return None; }\n\
        fn bump(xs: &mut [i64]) -> i64 { xs[0] = xs[0] + 1; return xs[0]; }\n";
    let xs = "let mut xs: array<i64> = [1, 2]; let r: Result<i64, i64> = v(5);";
    for (name, body, want) in [
        ("ok", "return r.unwrap_or(bump(xs)) * 10 + xs[0];", 52),
        ("err", "return v(0).unwrap_or(bump(xs)) * 10 + xs[0];", 22),
        (
            "order",
            "return w(xs).unwrap_or(bump(xs)) * 10 + xs[0];",
            121,
        ),
        (
            "nested",
            "return r.unwrap_or(v(3).unwrap_or(bump(xs))) * 10 + xs[0];",
            52,
        ),
        (
            "loop",
            "let mut i: i64 = 0; while r.unwrap_or(bump(xs)) > xs[0] { i = i + 1; } return i;",
            3,
        ),
        (
            "tags",
            "return (w(xs).is_none() as i64) * 100 + (w(xs).is_some() as i64) + xs[0];",
            200,
        ),
    ] {
        let program = format!("{pre}fn score() -> i64 {{ {xs} {body} }}\n");
        assert_parity(&format!("unwrap_or_{name}"), &program, want);
    }
    let program =
        format!("{pre}fn score() -> i64 {{ let z: i64 = 0; return v(5).unwrap_or(1 / z); }}\n");
    assert_ne!(
        mindc_test("unwrap_or_trap", &program, 5).0,
        0,
        "1 / 0 stops"
    );
    if let Some(ran) = run_native("unwrap_or_trap", &program) {
        assert_eq!(
            ran.status.code(),
            Some(79),
            "the division trap:\n{}",
            text(&ran)
        );
    }
}
