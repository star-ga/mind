// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The dead-value pass of the IR canonicalizer (`prune_dead`) deletes an
//! instruction whose result nobody reads. It used to delete EVERY such
//! instruction, with no test for a trap or an effect. So an unread `x / 0`
//! lost its defined trap (exit 79, docs/errors.md "Integer division trap") and
//! an unread call lost its effect. The pass sees only the top-level stream,
//! where every `let` is an output, so the default build did not show it. The
//! opt-in optimizer (`MIND_NATIVE_OPT=basic`) does: `0 * (7 / z)` folds to 0
//! and orphans the division, and a constant `if` splices its branch (with an
//! unread `let`) into the top-level stream. Measured on mindc 0.10.6: each
//! program below exited 0 (and printed nothing) with `basic`, and 79 without.
//!
//! The IR tests pin the rule on hand-built streams. The run tests pin it end to
//! end on the MLIR executable, beside the evaluator and the native backend.
//!
//! Gate: `cargo test --release --features "mlir-build std-surface
//!        cross-module-imports" --test prune_dead_keeps_traps`

mod common;

use libmind::ir::{BinOp, IRModule, Instr, ValueId, canonicalize_module};

fn canon(instrs: Vec<Instr>) -> Vec<Instr> {
    let mut m = IRModule::new();
    m.next_id = 8;
    m.instrs = instrs;
    canonicalize_module(&mut m);
    m.instrs
}

fn param(id: usize) -> Instr {
    Instr::Param {
        dst: ValueId(id),
        name: format!("p{id}"),
        index: id,
    }
}

fn bin(dst: usize, op: BinOp, lhs: usize, rhs: usize) -> Instr {
    Instr::BinOp {
        dst: ValueId(dst),
        op,
        lhs: ValueId(lhs),
        rhs: ValueId(rhs),
    }
}

/// Is an instruction with destination `id` still in the stream?
fn defines(instrs: &[Instr], id: usize) -> bool {
    instrs.iter().any(|i| match i {
        Instr::BinOp { dst, .. } | Instr::Call { dst, .. } => dst.0 == id,
        _ => false,
    })
}

/// `%0` is live (an output); `%5 = %1 <op> %2` is unread.
fn dead_binop(op: BinOp, lhs: Instr, rhs: Instr) -> Vec<Instr> {
    vec![
        param(0),
        Instr::Output(ValueId(0)),
        lhs,
        rhs,
        bin(5, op, 1, 2),
    ]
}

#[test]
fn an_unread_div_or_rem_that_may_trap_stays() {
    for op in [BinOp::Div, BinOp::Mod] {
        // A divisor that is not a constant: it may be zero at run time.
        let s = canon(dead_binop(op, Instr::ConstI64(ValueId(1), 7), param(2)));
        assert!(defines(&s, 5), "{op:?} by a parameter was deleted: {s:?}");
        // A zero divisor: constant_fold leaves it, and it must trap.
        let zero = Instr::ConstI64(ValueId(2), 0);
        let s = canon(dead_binop(op, Instr::ConstI64(ValueId(1), 7), zero));
        assert!(defines(&s, 5), "{op:?} by 0 was deleted: {s:?}");
        // MIN / -1 is a value and no stop; the table keeps each divisor of -1.
        let min = Instr::ConstI64(ValueId(1), i64::MIN);
        let s = canon(dead_binop(op, min, Instr::ConstI64(ValueId(2), -1)));
        assert!(defines(&s, 5), "{op:?} MIN by -1 was deleted: {s:?}");
        // The same with a dividend that is not known.
        let s = canon(dead_binop(op, param(1), Instr::ConstI64(ValueId(2), -1)));
        assert!(defines(&s, 5), "{op:?} x by -1 was deleted: {s:?}");
    }
}

#[test]
fn an_unread_call_stays() {
    let s = canon(vec![
        param(0),
        Instr::Output(ValueId(0)),
        Instr::Call {
            dst: ValueId(3),
            name: "effect".into(),
            args: vec![ValueId(0)],
            resolved_callee: None,
        },
    ]);
    assert!(defines(&s, 3), "an unread call was deleted: {s:?}");
}

#[test]
fn unread_pure_code_is_still_deleted() {
    // A div or rem by a constant other than 0 and -1 cannot trap.
    for (op, d) in [(BinOp::Div, 7), (BinOp::Mod, 7), (BinOp::Div, -2)] {
        let s = canon(dead_binop(op, param(1), Instr::ConstI64(ValueId(2), d)));
        assert!(!defines(&s, 5), "{op:?} by {d} was kept: {s:?}");
        assert!(
            !s.iter()
                .any(|i| matches!(i, Instr::ConstI64(ValueId(2), _))),
            "its constant divisor was kept: {s:?}"
        );
    }
    for op in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Lt, BinOp::Eq] {
        let s = canon(dead_binop(op, param(1), param(2)));
        assert!(!defines(&s, 5), "an unread {op:?} was kept: {s:?}");
    }
}

#[cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]
mod run {
    use super::common::{gate, mindc_bin};
    use std::path::Path;
    use std::process::{Command, Output};

    /// The unread value is a division by zero (or a call that traps, or a call
    /// that prints) that only the opt-in optimizer orphans.
    const MUL0: &str = "let z = 0;\nlet q = 0 * (7 / z);\n";
    const IF_DIV: &str = "let z = 0;\nlet r = if true { let q = 7 / z; 5 } else { 6 };\n";
    const IF_REM: &str = "let z = 0;\nlet r = if true { let q = 7 % z; 5 } else { 6 };\n";
    const IF_CALL: &str = "fn f(z: i64) -> i64 { return 7 / z; }\nlet z = 0;\n\
                           let r = if true { let q = f(z); 5 } else { 6 };\n";
    const IF_PRINT: &str = "fn f(x: i64) -> i64 { print(77); return x; }\nlet z = 4;\n\
                            let r = if true { let q = f(z); 5 } else { 6 };\n";
    /// The same division in a `fn main` body: the native backend admits it.
    const MAIN_MUL0: &str = "fn main() -> i64 {\n    let z = 0;\n    \
                             let q = 0 * (7 / z);\n    return 0;\n}\n";

    /// Build `src` as a one-file project and run it; `None` on a capability gap.
    fn build_run(src: &str, backend: &str, opt: Option<&str>) -> Option<Output> {
        let td = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(td.path().join("src")).expect("mkdir");
        std::fs::write(td.path().join("src/main.mind"), src).expect("write src");
        let toml = "[package]\nname = \"p290\"\nversion = \"0.1.0\"\n";
        std::fs::write(td.path().join("Mind.toml"), toml).expect("write toml");
        let exe = td.path().join("p290");
        let mut cmd = Command::new(mindc_bin());
        cmd.args(["build", "--backend", backend, "--no-cache", "--out"])
            .arg(&exe)
            .current_dir(td.path())
            .env_remove("MIND_NATIVE_OPT");
        if let Some(v) = opt {
            cmd.env("MIND_NATIVE_OPT", v);
        }
        let build = cmd.output().expect("run mindc build");
        if !gate::compiled("prune_dead_keeps_traps", &build) {
            return None;
        }
        Some(run_exe(&exe))
    }

    fn run_exe(exe: &Path) -> Output {
        Command::new(exe).output().expect("run artifact")
    }

    fn assert_traps(name: &str, src: &str, backend: &str, opt: Option<&str>) {
        assert_status(79, name, src, backend, opt);
    }

    fn assert_status(status: i32, name: &str, src: &str, backend: &str, opt: Option<&str>) {
        let Some(out) = build_run(src, backend, opt) else {
            return;
        };
        assert_eq!(
            out.status.code(),
            Some(status),
            "{name} ({backend}, MIND_NATIVE_OPT={opt:?}) must exit {status}; status {:?}",
            out.status
        );
    }

    #[test]
    fn mlir_executable_keeps_an_unread_trap() {
        for (name, src) in [("mul0", MUL0), ("if_div", IF_DIV), ("if_rem", IF_REM)] {
            assert_traps(name, src, "mlir", Some("basic"));
            assert_traps(name, src, "mlir", None);
        }
        assert_traps("if_call", IF_CALL, "mlir", Some("basic"));
        assert_traps("if_call", IF_CALL, "mlir", None);
    }

    #[test]
    fn mlir_executable_keeps_an_unread_call_effect() {
        for opt in [Some("basic"), None] {
            let Some(out) = build_run(IF_PRINT, "mlir", opt) else {
                return;
            };
            assert_eq!(
                out.status.code(),
                Some(0),
                "if_print status {:?}",
                out.status
            );
            let text = String::from_utf8_lossy(&out.stdout);
            assert_eq!(
                text.trim(),
                "77",
                "MIND_NATIVE_OPT={opt:?}: the call did not run"
            );
        }
    }

    #[test]
    fn native_backend_traps_too() {
        // The native backend admits no top-level statements; the fn body form.
        assert_traps("main_mul0", MAIN_MUL0, "native", Some("basic"));
        assert_traps("main_mul0", MAIN_MUL0, "mlir", Some("basic"));
    }

    /// The forms whose value is known, or read by nobody, keep the stop of their operand: in a
    /// `fn main` body on both back ends and, for the divisions, at the top level (the stream that
    /// the pass prunes).
    #[test]
    fn a_folded_or_unread_value_keeps_its_stop() {
        const DIVISIONS: [(&str, &str); 5] = [
            ("mul0", "0 * (7 / z)"),
            ("mul0_rem", "0 * (7 % z)"),
            ("x_minus_x", "(7 / z) - (7 / z)"),
            ("zero_div", "0 / (7 / z)"),
            ("unused", "7 / z"),
        ];
        for (name, value) in DIVISIONS {
            let lines = format!("let z = 0;\nlet q = {value};\n");
            for opt in [Some("basic"), None] {
                assert_status(79, name, &lines, "mlir", opt);
                in_main(79, name, &lines, opt);
            }
        }
        // The index comes from a call: a constant one is refused at build time.
        const INDEX: &str = "let a: [i64; 3] = [1, 2, 3];\nlet i = five();\n";
        const MIN_BY_M1: &str = "let a = 0 - 9223372036854775807 - 1;\nlet n = 0 - 1;\n\
                                 let q = 0 * (a / n);\nlet r = 0 * (a % n);\n";
        for opt in [Some("basic"), None] {
            in_main(77, "index", &format!("{INDEX}let q = 0 * a[i];\n"), opt);
            in_main(77, "unused_index", &format!("{INDEX}let q = a[i];\n"), opt);
            in_main(0, "min_by_minus_one", MIN_BY_M1, opt);
        }
    }

    fn in_main(status: i32, name: &str, lines: &str, opt: Option<&str>) {
        let src = format!(
            "fn five() -> i64 {{\n    return 5;\n}}\nfn main() -> i64 {{\n{lines}return 0;\n}}\n"
        );
        assert_status(status, name, &src, "mlir", opt);
        assert_status(status, name, &src, "native", opt);
    }

    #[test]
    fn evaluator_traps_too() {
        for src in [MUL0, IF_DIV, IF_REM, IF_CALL] {
            let module = libmind::parser::parse(src).expect("parses");
            let got = libmind::eval::eval_module(&module);
            assert!(
                matches!(got, Err(libmind::eval::EvalError::DivZero)),
                "the evaluator must stop on the division by zero of {src:?}; got {got:?}"
            );
        }
    }

    #[test]
    fn unread_pure_code_still_leaves_the_ir() {
        let td = tempfile::tempdir().expect("tempdir");
        let src = td.path().join("pure.mind");
        let text = "let z = 3;\nlet r = if true { let q = z * 7; let w = z / 7; 5 } else { 6 };\n";
        std::fs::write(&src, text).expect("write");
        let out = Command::new(mindc_bin())
            .arg(&src)
            .arg("--emit-ir")
            .env("MIND_NATIVE_OPT", "basic")
            .output()
            .expect("run mindc");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let ir = String::from_utf8_lossy(&out.stdout);
        assert!(
            ir.contains("const.i64 5"),
            "the taken branch is missing:\n{ir}"
        );
        assert!(
            !ir.contains(" mul ") && !ir.contains(" div "),
            "dead pure ops stayed:\n{ir}"
        );
    }
}
