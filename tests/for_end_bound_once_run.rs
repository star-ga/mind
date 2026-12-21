// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A range-`for` end bound is evaluated ONCE, before the first iteration.
//!
//! `for i in 0..s.n { s.n = 1; c = c + 1; }` with `s.n = 3` returned 3 in the
//! evaluator and 1 from the compiled artifact: the byte-neutral desugar
//! (`while i < END`) re-read a bound that lives in memory, and a field or
//! element store in the body changes that memory without a scalar `Assign`
//! that the hygiene gate could see. The `For` arm in `src/eval/lower.rs` now
//! takes the hygienic form (END lowered once, before the loop) for every bound
//! that is not built only from literals, names and pure operators.
//!
//! Each case runs on the evaluator and as an MLIR executable, and the two must
//! both equal the hand-computed value (kept under 256, the exit status width).
//! The executable runs under `timeout`, so a re-read bound that grows fails as
//! rc 124 instead of stalling. The native back end (the self-host lowering)
//! refuses a struct type by name, so it runs the raw-memory cases only.
//!
//! Gate: `MIND_BENCH_REQUIRE=1 cargo test --release --features "mlir-build
//! std-surface cross-module-imports" --test for_end_bound_once_run`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use libmind::{eval, parser};

const SRC: &str = r#"
struct S { n: i64 }

fn bound_of(s: S) -> i64 {
    return s.n
}

fn field_shrink() -> i64 {
    let mut s = S { n: 3 }
    let mut c: i64 = 0
    for i in 0..s.n {
        s.n = 1
        c = c + 1
    }
    return c
}

fn field_grow() -> i64 {
    let mut s = S { n: 3 }
    let mut c: i64 = 0
    for i in 0..s.n {
        s.n = s.n + 1
        c = c + 1
    }
    return c
}

fn elem_shrink() -> i64 {
    let mut a: [i64; 2] = [3, 0]
    let mut c: i64 = 0
    for i in 0..a[0] {
        a[0] = 1
        c = c + 1
    }
    return c
}

fn expr_of_field() -> i64 {
    let mut s = S { n: 3 }
    let mut c: i64 = 0
    for i in 0..(s.n * 2) {
        s.n = 1
        c = c + 1
    }
    return c
}

fn call_bound() -> i64 {
    let mut s = S { n: 3 }
    let mut c: i64 = 0
    for i in 0..bound_of(s) {
        s.n = 1
        c = c + 1
    }
    return c
}

fn field_with_continue() -> i64 {
    let mut s = S { n: 3 }
    let mut c: i64 = 0
    for i in 0..s.n {
        s.n = 1
        if i == 0 {
            continue
        }
        c = c + 10
    }
    return c
}

fn field_in_inner_loop() -> i64 {
    let mut s = S { n: 3 }
    let mut c: i64 = 0
    for i in 0..s.n {
        for j in 0..2 {
            s.n = 1
        }
        c = c + i
    }
    return c
}

fn field_unmodified() -> i64 {
    let s = S { n: 3 }
    let mut c: i64 = 0
    for i in 0..s.n {
        c = c + 1
    }
    return c
}

fn elem_other_slot() -> i64 {
    let mut a: [i64; 2] = [3, 0]
    let mut c: i64 = 0
    for i in 0..a[0] {
        a[1] = a[1] + 1
        c = c + 1
    }
    return c + a[1]
}

fn ident_bound() -> i64 {
    let n: i64 = 3
    let mut c: i64 = 0
    for i in 0..n {
        c = c + 1
    }
    return c
}
"#;

/// (case, expected value). The first seven change the bound's memory in the
/// body; the last three are controls whose bound the body does not change.
const CASES: &[(&str, i64)] = &[
    ("field_shrink", 3),
    ("field_grow", 3),
    ("elem_shrink", 3),
    ("expr_of_field", 6),
    ("call_bound", 3),
    ("field_with_continue", 20),
    ("field_in_inner_loop", 3),
    ("field_unmodified", 3),
    ("elem_other_slot", 6),
    ("ident_bound", 3),
];

/// Raw-memory cases: the bound is a load from linear memory. The native lane
/// admits this shape (it refuses a struct type and an element store by name),
/// so these three also run on the native back end.
const SRC_RAW: &str = r#"
fn raw_shrink() -> i64 {
    let p: i64 = __mind_alloc(8)
    __mind_store_i64(p, 3)
    let mut c: i64 = 0
    for i in 0..__mind_load_i64(p) {
        __mind_store_i64(p, 1)
        c = c + 1
    }
    return c
}

fn raw_grow() -> i64 {
    let p: i64 = __mind_alloc(8)
    __mind_store_i64(p, 3)
    let mut c: i64 = 0
    for i in 0..__mind_load_i64(p) {
        __mind_store_i64(p, __mind_load_i64(p) + 1)
        c = c + 1
    }
    return c
}

fn raw_unmodified() -> i64 {
    let p: i64 = __mind_alloc(8)
    __mind_store_i64(p, 3)
    let mut c: i64 = 0
    for i in 0..__mind_load_i64(p) {
        c = c + 1
    }
    return c
}
"#;

const RAW_CASES: &[(&str, i64)] = &[("raw_shrink", 3), ("raw_grow", 3), ("raw_unmodified", 3)];

fn eval_case(src: &str, case: &str) -> i64 {
    let src = format!("{src}\nlet __probe: i64 = {case}()\n");
    let module = parser::parse(&src).unwrap_or_else(|e| panic!("{case}: parse: {e:?}"));
    let mut env: HashMap<String, i64> = HashMap::new();
    match eval::eval_module_value_with_env(&module, &mut env, None) {
        Ok(eval::Value::Int(n)) => n,
        other => panic!("{case}: evaluator gave {other:?}"),
    }
}

/// Build `case` as an executable whose `main` returns it.
fn build(src: &str, case: &str, native: bool) -> (tempfile::TempDir, Output, PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let source = dir.path().join("main.mind");
    let main = format!("{src}\nfn main() -> i64 {{\n    return {case}()\n}}\n");
    std::fs::write(&source, main).expect("write main.mind");
    let artifact = dir.path().join("program");
    let mut cmd = Command::new(common::require_mindc());
    cmd.arg("build").arg(&source);
    if native {
        cmd.args(["--backend", "native", "--emit", "binary", "--out"])
            .arg(&artifact);
    } else {
        cmd.args(["--backend", "mlir", "--emit=binary"])
            .arg(format!("--out={}", artifact.display()));
    }
    let out = cmd
        .env("MINDC_STD_DIR", repo().join("std"))
        .env_remove("MINDC_NATIVE_ELF")
        .env_remove("MINDC_SO")
        .current_dir(repo())
        .output()
        .expect("run mindc build");
    (dir, out, artifact)
}

fn repo() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn run_artifact(artifact: &Path) -> i32 {
    let run = Command::new("timeout")
        .arg("20")
        .arg(artifact)
        .output()
        .expect("run the built executable under timeout");
    run.status.code().expect("exit code")
}

/// Every (source, case, expected value) row.
fn all_cases() -> Vec<(&'static str, &'static str, i64)> {
    let mut rows: Vec<(&str, &str, i64)> = CASES.iter().map(|(c, w)| (SRC, *c, *w)).collect();
    rows.extend(RAW_CASES.iter().map(|(c, w)| (SRC_RAW, *c, *w)));
    rows
}

#[test]
fn evaluator_reads_the_end_bound_once() {
    for (src, case, want) in all_cases() {
        assert_eq!(eval_case(src, case), want, "{case}: evaluator");
    }
}

#[test]
fn mlir_executable_matches_the_evaluator() {
    let mut ran = 0usize;
    let mut wrong: Vec<String> = Vec::new();
    for (src, case, want) in all_cases() {
        let (_dir, out, artifact) = build(src, case, false);
        if !common::gate::compiled(&format!("for_end_bound_once_run/{case}"), &out) {
            continue;
        }
        let got = run_artifact(&artifact);
        ran += 1;
        let eval = eval_case(src, case);
        if i64::from(got) != want || eval != want {
            wrong.push(format!("{case}: mlir={got} evaluator={eval} want={want}"));
        }
    }
    println!("SDLC-GATE for_end_bound_once_run mlir ran={ran}");
    assert!(wrong.is_empty(), "end bound re-read:\n{}", wrong.join("\n"));
}

#[test]
fn native_runs_the_raw_cases_and_refuses_the_struct_source_by_name() {
    if !common::native_backend_host() {
        return;
    }
    let (_dir, out, artifact) = build(SRC, "field_shrink", true);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(3), "struct source: {err}");
    assert!(err.contains("(lane.type.named)"), "struct source: {err}");
    assert!(!artifact.exists(), "a refusal wrote an artifact");
    let mut ran = 0usize;
    let mut wrong: Vec<String> = Vec::new();
    for (case, want) in RAW_CASES {
        let (_dir, out, artifact) = build(SRC_RAW, case, true);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{case}: native build: {err}");
        let got = run_artifact(&artifact);
        ran += 1;
        if i64::from(got) != *want {
            wrong.push(format!("{case}: native={got} want={want}"));
        }
    }
    println!("SDLC-GATE for_end_bound_once_run native ran={ran}");
    assert_eq!(ran, RAW_CASES.len());
    assert!(wrong.is_empty(), "native end bound:\n{}", wrong.join("\n"));
}
