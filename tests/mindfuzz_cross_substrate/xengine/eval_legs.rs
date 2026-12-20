// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The in-process and evaluator legs: the preview IR interpreter, the `mindc
//! test` evaluator, and the mic@3 VM for the known-divergence reproducers.

use std::fs;
use std::path::Path;
use std::process::Command;

use super::proc_legs::run_deadline;
use super::{Out, lit};
use crate::{Expr, Program};

/// True when the program has no loop and no `if` expression. The preview IR
/// interpreter models `ConstI64` and `BinOp` only; `If`, `While`, `Call`,
/// `Return` and `Param` are no-ops there, so only this subset has an answer.
fn straight_line(p: &Program) -> bool {
    p.loop_accum.is_none()
        && p.for_cont.is_none()
        && !p.lets.iter().any(|e| matches!(e, Expr::IfElse { .. }))
        && !matches!(p.ret, Expr::IfElse { .. })
}

/// The program as a closed top-level module with the probe bound to `a`:
/// `let a = <p>; let v0 = ..; (ret) + 0`. The `+ 0` makes the last `BinOp` the
/// result, which is the value the interpreter reports.
fn closed_source(p: &Program, a: i64) -> String {
    let mut s = format!("let a = {};\n", lit(a));
    for (k, e) in p.lets.iter().enumerate() {
        s.push_str(&format!("let v{k} = "));
        crate::emit_expr(e, &mut s);
        s.push_str(";\n");
    }
    s.push('(');
    crate::emit_expr(&p.ret, &mut s);
    s.push_str(") + 0");
    s
}

/// Parse, lower and interpret a closed top-level module, with panics caught.
pub fn run_closed(text: &str) -> Out {
    let text = text.to_string();
    let result = std::panic::catch_unwind(move || {
        let module = libmind::parser::parse(&text).map_err(|e| format!("parse: {e:?}"))?;
        let ir = libmind::eval::lower_to_ir(&module).map_err(|e| format!("lower: {e:?}"))?;
        Ok::<libmind::eval::Value, String>(libmind::eval::eval_ir(&ir))
    });
    match result {
        Ok(Ok(libmind::eval::Value::Int(n))) => Out::Val(n),
        Ok(Ok(other)) => Out::Err(format!("a non-integer result: {other:?}")),
        Ok(Err(m)) => Out::Err(m),
        Err(_) => Out::Panic,
    }
}

/// The IR-interpreter leg over every probe.
pub fn ir_interp(p: &Program, probes: &[i64]) -> Vec<Out> {
    if straight_line(p) {
        probes
            .iter()
            .map(|&a| run_closed(&closed_source(p, a)))
            .collect()
    } else {
        vec![
            Out::Na("the preview IR interpreter models no If, While, Call or Return".into());
            probes.len()
        ]
    }
}

/// The `mindc test` evaluator leg: one `#[test]` per probe asserting
/// `f(p) == ref`; with no numeric reference the test asserts only that `f(p)`
/// evaluates (`got == got`). Run as one `mindc test` process per program.
pub fn mindc_test(
    bin: &Path,
    work: &Path,
    label: &str,
    src: &str,
    probes: &[i64],
    refs: &[Option<i64>],
) -> Vec<Out> {
    let stem = format!("xfz_{label}");
    let path = work.join(format!("{stem}.mind"));
    let mut text = String::from(src);
    for (k, (&p, r)) in probes.iter().zip(refs).enumerate() {
        let want = r.map_or("got".to_string(), lit);
        text.push_str(&format!(
            "\n#[test]\nfn xfz_p{k:02}() {{\n    let got: i64 = f({});\n    \
             assert got == {want}, \"p{k:02}\";\n}}\n",
            lit(p)
        ));
    }
    fs::write(&path, &text).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    let ran = run_deadline(Command::new(bin).arg("test").arg(&path), 120);
    let report = format!(
        "{}{}",
        String::from_utf8_lossy(&ran.stdout),
        String::from_utf8_lossy(&ran.stderr)
    );
    let excerpt: String = report
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(6)
        .collect::<Vec<_>>()
        .join(" | ")
        .chars()
        .take(400)
        .collect();
    probes
        .iter()
        .zip(refs)
        .enumerate()
        .map(|(k, (_, r))| {
            let name = format!("xfz_p{k:02}");
            if report.contains(&format!("::{name} ... ok")) {
                r.map_or(Out::Ok, Out::Val)
            } else if report.contains(&format!("::{name} ... FAILED")) {
                Out::Err(format!("test failed: {excerpt}"))
            } else {
                Out::Err(format!("test not reported: {excerpt}"))
            }
        })
        .collect()
}

/// The mic@3 VM leg for a source that is not a generated program: emit mic@3,
/// parse it back, and execute `f` in the VM, with panics caught.
pub fn mic3_vm(bin: &Path, work: &Path, src: &str, probes: &[i64]) -> Vec<Out> {
    let n = probes.len();
    let path = work.join("vm.mind");
    fs::write(&path, src).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    match crate::emit_mic3(bin, &path, &work.join("vm.mic3")) {
        Err(e) => vec![Out::Err(format!("emit-mic3: {e}")); n],
        Ok(bytes) => match libmind::ir::compact::v3::parse_mic3(&bytes) {
            Err(e) => vec![Out::Err(format!("parse_mic3: {e:?}")); n],
            Ok(module) => probes.iter().map(|&a| run_vm(&module, a)).collect(),
        },
    }
}

fn run_vm(module: &libmind::ir::IRModule, a: i64) -> Out {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::mic3vm::eval_fn(module, "f", a)
    }));
    match result {
        Ok(Ok(v)) => Out::Val(v),
        Ok(Err(e)) => Out::Err(e),
        Err(_) => Out::Panic,
    }
}
