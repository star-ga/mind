// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Integer division trap, held by EVERY engine (docs/determinism.md section 1,
//! docs/errors.md "Integer division trap"; closure row 215).
//!
//! The rule: `x / 0` and `x % 0` trap at every integer width, and i64
//! `INT_MIN / -1` and `INT_MIN % -1` trap too. A compiled program ends with
//! exit status 79 and writes nothing more. An in-process engine has no process
//! to end, so its trap is the typed `EvalError` of the same event
//! (`DivZero`, `DivOverflow`), and the `mind eval` CLI exits 79 on it. Every
//! other division gives its ordinary value in every engine.
//!
//! The engines under test:
//!   * the tree evaluator (`eval_module_value_with_env_mode`, the entry
//!     `mindc test` runs test bodies through),
//!   * the IR interpreter (`eval_ir`),
//!   * `mind eval` (the CLI over the tree evaluator),
//!   * `mindc test` (the runner),
//!   * the MLIR build and the native build, run as real binaries.
//!
//! The oracle is `spec`, written from the rule, not from any engine. A case
//! whose value would collide with the trap status 79 is not in the table, so a
//! status of 79 always means a trap.
//!
//! Gate: `cargo test --release --no-default-features
//!        --features mlir-build,std-surface,cross-module-imports
//!        --test div_trap_engine_parity`

#![cfg(feature = "std-surface")]

mod common;

use libmind::{eval, parser};
use std::collections::HashMap;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::process::Command;

/// What one engine did with one division.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Out {
    Trap,
    Val(i64),
    Other(String),
}

impl Out {
    /// A compiled program reports its value through the exit status, so every
    /// engine is compared on the low 8 bits of its value.
    fn masked(&self) -> Out {
        match self {
            Out::Val(v) => Out::Val(v & 0xff),
            other => other.clone(),
        }
    }
}

/// The rule, from docs/determinism.md section 1. Independent of every engine.
fn spec(op: char, a: i64, b: i64) -> Out {
    if b == 0 || (a == i64::MIN && b == -1) {
        return Out::Trap;
    }
    Out::Val(match op {
        '/' => a / b,
        _ => a % b,
    })
}

const MAX: i64 = i64::MAX;
const MIN: i64 = i64::MIN;

/// `(op, a, b)`. Traps, edge values, and the ordinary-division controls.
const CASES: &[(char, i64, i64)] = &[
    ('/', 7, 1),
    ('/', 7, -1),
    ('/', -7, -1),
    ('/', 7, 0),
    ('/', 0, 0),
    ('/', MIN, -1),
    ('/', MIN, 1),
    ('/', MIN + 1, -1),
    ('/', MAX, -1),
    ('%', 7, 3),
    ('%', -7, 3),
    ('%', 7, -1),
    ('%', 7, 0),
    ('%', MIN, -1),
    ('%', MIN, 1),
];

/// The in-process engines run these too, which the compiled legs skip for time.
const COMPILED_CASES: &[(char, i64, i64)] = &[
    ('/', 7, 1),
    ('/', 7, -1),
    ('/', 7, 0),
    ('/', MIN, -1),
    ('/', MIN + 1, -1),
    ('%', -7, 3),
    ('%', 7, 0),
    ('%', MIN, -1),
    ('%', MIN, 1),
];

/// A source expression for `v`. `INT_MIN` has no literal, and `-` of a literal
/// is spelled `0 - n` so every engine reads one form.
fn lit(v: i64) -> String {
    if v == i64::MIN {
        "((0 - 9223372036854775807) - 1)".to_string()
    } else if v < 0 {
        format!("(0 - {})", -v)
    } else {
        v.to_string()
    }
}

fn is_trap_text(text: &str) -> bool {
    text.contains("division by zero") || text.contains("division overflow")
}

fn panic_text(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        return format!("panic: {s}");
    }
    if let Some(s) = payload.downcast_ref::<String>() {
        return format!("panic: {s}");
    }
    "panic".to_string()
}

fn fn_src(op: char) -> String {
    format!("fn f(a: i64, b: i64) -> i64 {{ return a {op} b; }}\n")
}

/// The tree evaluator, the entry `mindc test` uses.
fn tree_leg(op: char, a: i64, b: i64) -> Out {
    let src = format!("{}f({}, {})", fn_src(op), lit(a), lit(b));
    let run = catch_unwind(AssertUnwindSafe(|| {
        let module = parser::parse(&src).expect("parse");
        let mut env = HashMap::new();
        eval::eval_module_value_with_env_mode(&module, &mut env, None, eval::ExecMode::Preview)
    }));
    match run {
        Ok(Ok(eval::Value::Int(v))) => Out::Val(v),
        Ok(Err(e)) if is_trap_text(&e.to_string()) => Out::Trap,
        Ok(other) => Out::Other(format!("{other:?}")),
        Err(p) => Out::Other(panic_text(p)),
    }
}

/// The IR interpreter over the straight-line lowering of `a op b`.
fn ir_leg(op: char, a: i64, b: i64) -> Out {
    let src = format!("{} {op} {}", lit(a), lit(b));
    let run = catch_unwind(AssertUnwindSafe(|| {
        let module = parser::parse(&src).expect("parse");
        let ir = eval::lower_to_ir(&module).expect("lowering");
        run_ir(&ir)
    }));
    match run {
        Ok(out) => out,
        Err(p) => Out::Other(panic_text(p)),
    }
}

fn run_ir(ir: &libmind::ir::IRModule) -> Out {
    match eval::eval_ir(ir) {
        Ok(eval::Value::Int(v)) => Out::Val(v),
        Err(e) if is_trap_text(&e.to_string()) => Out::Trap,
        other => Out::Other(format!("{other:?}")),
    }
}

fn scratch(label: &str) -> PathBuf {
    let dir = common::scratch_dir("div_trap_engine_parity").join(label);
    fs::create_dir_all(&dir).expect("create case dir");
    dir
}

fn case_label(prefix: &str, op: char, a: i64, b: i64) -> String {
    let o = if op == '/' { "div" } else { "mod" };
    format!("{prefix}_{o}_{a}_{b}").replace('-', "m")
}

/// `mind eval`: a trap exits 79 with nothing on stdout; a value prints.
fn cli_leg(op: char, a: i64, b: i64) -> Out {
    let src = format!("{}f({}, {})", fn_src(op), lit(a), lit(b));
    let ran = Command::new(common::mind_bin())
        .args(["eval", &src])
        .output()
        .expect("spawn mind eval");
    // The one-shot preview prints the value on line 1, then the lowered IR.
    let stdout = String::from_utf8_lossy(&ran.stdout).to_string();
    let first = stdout.lines().next().unwrap_or("").trim().to_string();
    match (ran.status.code(), first.parse::<i64>()) {
        (Some(79), _) if stdout.is_empty() => Out::Trap,
        (Some(0), Ok(v)) => Out::Val(v),
        _ => Out::Other(format!(
            "status {:?} stdout {stdout:?} stderr {:?}",
            ran.status,
            String::from_utf8_lossy(&ran.stderr)
        )),
    }
}

/// `mindc test` over a test that asserts the value the rule gives. A trap
/// fails the test with its trap text; a wrong value fails it with the assert.
fn runner_leg(op: char, a: i64, b: i64) -> Out {
    let want = match spec(op, a, b) {
        Out::Val(v) => v,
        _ => 0,
    };
    let label = case_label("t", op, a, b);
    let path = scratch(&label).join("case.mind");
    let src = format!(
        "{}fn score() -> i64 {{ return f({}, {}); }}\n#[test]\nfn parity() {{\n    \
         let got: i64 = score();\n    assert got == {}, \"score\";\n}}\n",
        fn_src(op),
        lit(a),
        lit(b),
        lit(want)
    );
    fs::write(&path, src).expect("write test source");
    let ran = Command::new(common::require_mindc())
        .arg("test")
        .arg(&path)
        .output()
        .expect("spawn mindc test");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&ran.stdout),
        String::from_utf8_lossy(&ran.stderr)
    );
    if ran.status.success() && text.contains("1 passed; 0 failed") {
        return Out::Val(want);
    }
    if text.contains("case::parity ... FAILED") && is_trap_text(&text) && !text.contains("panick") {
        return Out::Trap;
    }
    Out::Other(text)
}

fn compiled_leg(native: bool, op: char, a: i64, b: i64) -> Option<Out> {
    let dir = scratch(&case_label(if native { "n" } else { "m" }, op, a, b));
    fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let out = dir.join("p.bin");
    let _ = fs::remove_file(&out);
    let main = dir.join("main.mind");
    fs::write(
        &main,
        format!(
            "{}fn main() -> i64 {{ return f({}, {}); }}\n",
            fn_src(op),
            lit(a),
            lit(b)
        ),
    )
    .expect("write src");
    let mut cmd = Command::new(common::require_mindc());
    cmd.arg("build");
    if native {
        cmd.arg("--backend=native");
    } else {
        cmd.args(["--backend=mlir", "--emit=binary"]);
    }
    let built = cmd
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .arg(format!("--out={}", out.display()))
        .arg(&main)
        .output()
        .expect("spawn mindc build");
    let target = if native {
        "div_trap_engine_parity::native"
    } else {
        "div_trap_engine_parity::mlir"
    };
    if !common::gate::compiled(target, &built) {
        return None;
    }
    assert!(
        out.exists(),
        "{target}: build exited 0 but wrote no binary:\n{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let ran = Command::new(&out).output().expect("run artifact");
    Some(match (ran.status.code(), ran.stdout.as_slice()) {
        (Some(79), []) => Out::Trap,
        (Some(c), _) => Out::Val(c as i64),
        (None, _) => Out::Other(format!("no exit status: {:?}", ran.status)),
    })
}

fn check_leg(name: &str, cases: &[(char, i64, i64)], leg: impl Fn(char, i64, i64) -> Option<Out>) {
    let mut bad = Vec::new();
    let mut ran = 0;
    for &(op, a, b) in cases {
        let Some(got) = leg(op, a, b) else { return };
        ran += 1;
        let want = spec(op, a, b);
        if got.masked() != want.masked() {
            bad.push(format!("{a} {op} {b}: want {want:?}, {name} gave {got:?}"));
        }
    }
    assert!(ran > 0, "{name}: no case ran");
    assert!(
        bad.is_empty(),
        "{name} breaks the division rule:\n{}",
        bad.join("\n")
    );
}

#[test]
fn tree_evaluator_follows_the_division_rule() {
    check_leg("tree evaluator", CASES, |o, a, b| Some(tree_leg(o, a, b)));
}

#[test]
fn ir_interpreter_follows_the_division_rule() {
    check_leg("IR interpreter", CASES, |o, a, b| Some(ir_leg(o, a, b)));
}

#[test]
fn mind_eval_cli_follows_the_division_rule() {
    check_leg("mind eval", COMPILED_CASES, |o, a, b| {
        Some(cli_leg(o, a, b))
    });
}

#[test]
fn mindc_test_runner_follows_the_division_rule() {
    check_leg("mindc test", COMPILED_CASES, |o, a, b| {
        Some(runner_leg(o, a, b))
    });
}

/// Controls: the oracle itself. A rule that traps everything, or nothing,
/// fails here, so the tests above cannot pass on a degenerate `spec`.
#[test]
fn the_oracle_separates_traps_from_values() {
    let traps = CASES
        .iter()
        .filter(|&&(o, a, b)| spec(o, a, b) == Out::Trap)
        .count();
    assert_eq!(traps, 5, "the table holds five trapping cases");
    assert_eq!(CASES.len() - traps, 10, "and ten ordinary divisions");
    for &(o, a, b) in CASES {
        if let Out::Val(v) = spec(o, a, b) {
            assert_ne!(v & 0xff, 79, "{a} {o} {b} would read as a trap status");
        }
    }
}

/// The differential: the tree evaluator, the IR interpreter, the MLIR binary
/// and the native binary agree with each other on every case, not only with
/// `spec`. Needs the MLIR back end; without it the step is a coded skip.
#[test]
fn every_engine_gives_the_same_outcome() {
    let mut bad = Vec::new();
    let mut compared = 0;
    for &(op, a, b) in COMPILED_CASES {
        let mut legs = vec![("tree", tree_leg(op, a, b)), ("ir", ir_leg(op, a, b))];
        match compiled_leg(false, op, a, b) {
            Some(out) => legs.push(("mlir", out)),
            None => return,
        }
        if common::native_backend_host() {
            match compiled_leg(true, op, a, b) {
                Some(out) => legs.push(("native", out)),
                None => return,
            }
        }
        compared += 1;
        let first = legs[0].1.masked();
        if legs.iter().any(|(_, o)| o.masked() != first) {
            bad.push(format!("{a} {op} {b}: {legs:?}"));
        }
    }
    assert!(compared > 0, "no case was compared");
    assert!(bad.is_empty(), "engines disagree:\n{}", bad.join("\n"));
}

/// u64 divides as unsigned and traps ONLY on a zero divisor. The tree
/// evaluator tracks a u64 by its top-level `let` annotation.
#[test]
fn unsigned_zero_divisor_traps_in_the_tree_evaluator() {
    let run = |op: char, a: u64, b: u64| -> Out {
        let src = format!("let a: u64 = {a};\nlet b: u64 = {b};\na {op} b");
        let run = catch_unwind(AssertUnwindSafe(|| {
            let module = parser::parse(&src).expect("parse");
            let mut env = HashMap::new();
            eval::eval_module_value_with_env_mode(&module, &mut env, None, eval::ExecMode::Preview)
        }));
        match run {
            Ok(Ok(eval::Value::Int(v))) => Out::Val(v),
            Ok(Err(e)) if is_trap_text(&e.to_string()) => Out::Trap,
            Ok(other) => Out::Other(format!("{other:?}")),
            Err(p) => Out::Other(panic_text(p)),
        }
    };
    assert_eq!(run('/', 7, 0), Out::Trap, "u64 7 / 0");
    assert_eq!(run('%', 7, 0), Out::Trap, "u64 7 % 0");
    assert_eq!(run('/', 7, 2), Out::Val(3), "u64 7 / 2 is unchanged");
    assert_eq!(run('%', 7, 2), Out::Val(1), "u64 7 % 2 is unchanged");
    assert_eq!(run('/', 0, 5), Out::Val(0), "u64 0 / 5 is unchanged");
}

/// An `i32` zero divisor traps; `i32::MIN / -1` is not a trap: the sign-extended
/// values divide as i64 and the binding narrows the result back to `MIN`, as the
/// compiled builds do (docs/errors.md "Integer division trap").
#[test]
fn narrow_signed_widths_follow_the_division_rule() {
    let run = |a: i64, b: i64| -> Out {
        let src = format!(
            "fn f(a: i32, b: i32) -> i32 {{ return a / b; }}\nlet r: i32 = f({}, {});\nr",
            lit(a),
            lit(b)
        );
        let run = catch_unwind(AssertUnwindSafe(|| {
            let module = parser::parse(&src).expect("parse");
            let mut env = HashMap::new();
            eval::eval_module_value_with_env_mode(&module, &mut env, None, eval::ExecMode::Preview)
        }));
        match run {
            Ok(Ok(eval::Value::Int(v))) => Out::Val(v),
            Ok(Err(e)) if is_trap_text(&e.to_string()) => Out::Trap,
            Ok(other) => Out::Other(format!("{other:?}")),
            Err(p) => Out::Other(panic_text(p)),
        }
    };
    let min32 = i32::MIN as i64;
    assert_eq!(run(5, 0), Out::Trap, "i32 5 / 0");
    assert_eq!(run(min32, -1), Out::Val(min32), "i32 MIN / -1 wraps to MIN");
    assert_eq!(run(min32, 1), Out::Val(min32), "i32 MIN / 1");
    assert_eq!(run(7, -1), Out::Val(-7), "i32 7 / -1");
}
