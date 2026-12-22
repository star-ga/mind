// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The report of a failed evaluation of the `mind` command.

use libmind::eval;

/// A failed one-shot evaluation: the report, then, for an integer division
/// trap, the exit status 79 of a compiled build (docs/errors.md).
pub(crate) fn report_eval_failure(err: eval::EvalError, src: &str, module: &libmind::ast::Module) {
    let trap = err.is_div_trap();
    report_eval_error(err, src, module);
    if trap {
        std::process::exit(eval::int_div::DIV_TRAP_EXIT_CODE);
    }
}

pub(crate) fn report_eval_error(err: eval::EvalError, src: &str, _module: &libmind::ast::Module) {
    match err {
        eval::EvalError::TypeError { msg, diagnostics } => {
            eprintln!("Evaluation error: type error");
            eprintln!("{msg}");
            for d in &diagnostics {
                eprintln!("{}", libmind::diagnostics::render(src, d));
            }
        }
        other => {
            eprintln!("Evaluation error: {other}");
        }
    }
}
