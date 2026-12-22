// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The division rule for `u64` and the narrow widths. A submodule of `div_trap_engine_parity`.

use super::*;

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
