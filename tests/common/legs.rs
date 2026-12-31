// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One-source legs for the language-form tests (`range_bound_expr`, `block_expr_value`).
//!
//! A program takes the same four routes: `mindc check`, the MLIR executable
//! (the exit status is the value that `main` returns), the native executable and
//! the `mindc test` evaluator. Each route returns what it did, so a test pins
//! every route by name. The native route reports a refusal with its `lane.` key
//! instead of failing, because the pure-MIND native front end is a separate
//! compiler that may refuse a form the Rust front end takes.

use std::path::PathBuf;
use std::process::Command;

use super::{gate, mindc_bin, scratch_dir};

/// What the native route did with one program.
#[derive(Debug, PartialEq, Eq)]
pub enum Native {
    /// An image was written and ran; the value is its exit status.
    Ran(i32),
    /// The native back end refused the program with this `lane.` or `native.` key.
    Refused(String),
    /// Any other end (a compile error, a crash): the first line that says `error`.
    Failed(String),
}

fn write_src(target: &str, stem: &str, src: &str) -> PathBuf {
    let path = scratch_dir(target).join(format!("{stem}.mind"));
    std::fs::write(&path, src).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    path
}

fn text(out: &std::process::Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// Does the program call a `Result` or `Option` method of the stdlib table (row 209)?
#[allow(dead_code)]
pub fn calls_sum_method(src: &str) -> bool {
    let Ok(module) = libmind::parser::parse(src) else {
        return false;
    };
    let dump = format!("{module:?}");
    [
        "is_ok",
        "is_err",
        "is_some",
        "is_none",
        "unwrap",
        "unwrap_or",
    ]
    .iter()
    .any(|m| dump.contains(&format!("method: \"{m}\"")))
}

/// [`calls_sum_method`] for a file of the repository.
#[allow(dead_code)]
pub fn sum_file(rel: &str) -> bool {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(path).is_ok_and(|src| calls_sum_method(&src))
}

/// The errors that refuse a program of the tables by name: a part of the text and its code. Another
/// error is no reason for a refusal.
const REFUSALS: [(&str, &str); 6] = [
    (" cannot hold this value ", "E2001"),
    (" cannot hold this value ", "E2036"),
    (
        "expected a number of at most 255, and this is a value of the type ",
        "E2001",
    ),
    (" here, and this is the type `", "E2001"),
    (" is a constant, and a constant does not change", "E2009"),
    (": write one argument for each declared parameter", "E2005"),
];

/// `mindc check` refuses the file of the repository, and each error is one of [`REFUSALS`].
#[allow(dead_code)]
pub fn refused_by_name(rel: &str) -> bool {
    let out = Command::new(mindc_bin())
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["check", "--no-fmt", "--no-lint", rel])
        .output()
        .expect("spawn mindc check");
    let said = text(&out);
    let mut errors = said.lines().filter(|l| l.contains(": error: ")).peekable();
    let listed = |l: &str| {
        let ends = |code: &str| l.ends_with(&format!("::{code}]"));
        REFUSALS
            .iter()
            .any(|(part, code)| l.contains(part) && ends(code))
    };
    out.status.code() == Some(1) && errors.peek().is_some() && errors.all(listed)
}

/// Is `code` the code of an error, `E6009`?
#[allow(dead_code)]
pub fn is_code(code: &str) -> bool {
    let digits = code.strip_prefix('E');
    digits.is_some_and(|d| d.len() == 4 && d.bytes().all(|b| b.is_ascii_digit()))
}

/// The code of a refusal. `err:<exit status>` where an error has no code or two have not the same.
#[allow(dead_code)]
pub fn code(out: &std::process::Output) -> String {
    let said = String::from_utf8_lossy(&out.stderr);
    let mut codes = (said.lines().filter(|l| l.starts_with("error"))).map(|l| {
        // The text behind the head can quote another code.
        let head = l.split_once(": ").map_or(l, |(head, _)| head);
        let code = head.split_once("][").and_then(|(_, rest)| rest.get(..5));
        code.filter(|code| is_code(code))
    });
    match codes.next().flatten() {
        Some(first) if codes.all(|code| code == Some(first)) => first.to_string(),
        _ => format!("err:{}", out.status.code().unwrap_or(-1)),
    }
}

/// `mindc check --no-fmt`: the exit status and the combined output.
#[allow(dead_code)]
pub fn check(target: &str, stem: &str, src: &str) -> (i32, String) {
    let path = write_src(target, stem, src);
    let out = Command::new(mindc_bin())
        .args(["check", "--no-fmt"])
        .arg(&path)
        .output()
        .expect("spawn mindc check");
    (out.status.code().unwrap_or(-1), text(&out))
}

/// Build with the MLIR back end and run: the exit status, or `None` when the
/// host has no MLIR toolchain and the capability gate routed the skip.
#[allow(dead_code)]
pub fn mlir_exit(target: &str, stem: &str, src: &str) -> Option<i32> {
    let path = write_src(target, stem, src);
    let exe = path.with_extension("mlir-bin");
    let _ = std::fs::remove_file(&exe);
    let out = Command::new(mindc_bin())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .arg(&path)
        .output()
        .expect("spawn mindc build --backend mlir");
    if !gate::compiled(target, &out) {
        return None;
    }
    assert!(exe.exists(), "{stem}: no executable at {}", exe.display());
    let run = Command::new("timeout")
        .arg("20")
        .arg(&exe)
        .output()
        .expect("run the MLIR executable");
    Some(run.status.code().expect("exit status"))
}

/// Build with the native back end and run.
#[allow(dead_code)]
pub fn native(target: &str, stem: &str, src: &str) -> Native {
    let path = write_src(target, stem, src);
    let exe = path.with_extension("native-bin");
    let _ = std::fs::remove_file(&exe);
    let out = Command::new(mindc_bin())
        .args(["build", "--backend", "native", "--no-cache", "--out"])
        .arg(&exe)
        .arg(&path)
        .output()
        .expect("spawn mindc build --backend native");
    let msg = text(&out);
    if out.status.success() && exe.exists() {
        let run = Command::new("timeout")
            .arg("20")
            .arg(&exe)
            .output()
            .expect("run the native image");
        return Native::Ran(run.status.code().expect("exit status"));
    }
    let named = |open: &str, close: char| {
        let at = msg.find(open)? + 1;
        msg[at..].split_once(close).map(|(key, _)| key.to_string())
    };
    let key = named("(lane.", ')').or_else(|| named("[native.", ']'));
    match key {
        Some(k) => Native::Refused(k),
        None => Native::Failed(
            msg.lines()
                .find(|l| l.contains("error"))
                .unwrap_or_else(|| msg.lines().next().unwrap_or(""))
                .to_string(),
        ),
    }
}

/// `mindc test`: the exit status and the combined output.
#[allow(dead_code)]
pub fn eval_test(target: &str, stem: &str, src: &str) -> (i32, String) {
    let path = write_src(target, stem, src);
    let out = Command::new(mindc_bin())
        .arg("test")
        .arg(&path)
        .output()
        .expect("spawn mindc test");
    (out.status.code().unwrap_or(-1), text(&out))
}

/// `mindc fmt` on one source: the formatted text, and the status of `mindc fmt --check`
/// on the result (0 when the formatter is idempotent on its own output).
#[allow(dead_code)]
pub fn fmt_roundtrip(target: &str, stem: &str, src: &str) -> (String, i32) {
    let path = write_src(target, stem, src);
    let run = |args: &[&str]| {
        Command::new(mindc_bin())
            .arg("fmt")
            .args(args)
            .arg(&path)
            .output()
            .expect("spawn mindc fmt")
    };
    let first = run(&[]);
    assert!(
        first.status.success(),
        "{stem}: mindc fmt: {}",
        text(&first)
    );
    let formatted = std::fs::read_to_string(&path).expect("read the formatted file");
    let again = run(&["--check"]);
    (formatted, again.status.code().unwrap_or(-1))
}
