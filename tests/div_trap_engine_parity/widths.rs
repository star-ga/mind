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

/// A zero divisor in the initializer of a constant is the trap, not "not const-evaluable"; any
/// other error of an initializer keeps its text. Mutant: no `is_div_trap` test in `of_const`.
#[test]
fn a_zero_divisor_in_a_constant_is_the_trap() {
    let run = |src: &str| {
        let module = parser::parse(src).expect("parse");
        let mut env = HashMap::new();
        eval::eval_module_value_with_env_mode(&module, &mut env, None, eval::ExecMode::Preview)
    };
    for src in [
        "const K: i64 = 1 / 0;\nK",
        "const K: i64 = 7 % 0;\nK",
        "const K: array<i64> = [1, 5 / 0];\nK[1]",
    ] {
        let error = run(src).expect_err(src);
        assert!(error.is_div_trap(), "{src}: {error}");
    }
    assert!(matches!(
        run("const K: i64 = 6 / 3;\nK"),
        Ok(eval::Value::Int(2))
    ));
    let other = run("const K: i64 = no_such_name;\nK").expect_err("an unknown name");
    assert!(!other.is_div_trap(), "{other}");
}

/// The tree evaluator and the IR interpreter divide a tensor of integers as its elements: the
/// quotient is an integer of the type, and a zero divisor is the trap. A float tensor keeps its
/// fraction. Mutant: the quotient of the two `f64` in `int_div::fill`.
#[test]
fn a_tensor_divides_as_its_elements() {
    let fill = |got: Result<eval::Value, eval::EvalError>| match got {
        Ok(eval::Value::Tensor(tensor)) => tensor.fill,
        Err(error) if error.is_div_trap() => None,
        other => panic!("{other:?}"),
    };
    let run = |ty: &str, a: &str, b: &str| {
        let src = format!("let a: Tensor[{ty},(2)] = {a}; let b: Tensor[{ty},(2)] = {b}; a / b");
        let module = parser::parse(&src).expect("parse");
        let tree = eval::eval_module_value_with_env(&module, &mut HashMap::new(), Some(&src));
        (fill(tree), module)
    };
    for (ty, a, b, want) in [
        ("i32", "7", "2", Some(3.0)),
        ("i32", "-7", "2", Some(-3.0)),
        ("i32", "-2147483648", "-1", Some(-2147483648.0)),
        ("i32", "7", "0", None),
        ("i64", "7", "2", Some(3.0)),
        ("i64", "7", "0", None),
        ("f32", "7", "2", Some(3.5)),
    ] {
        let (tree, module) = run(ty, a, b);
        assert_eq!(tree, want, "tree: {ty} {a} / {b}");
        let ir = eval::lower_to_ir(&module).expect("lowering");
        assert_eq!(fill(eval::eval_ir(&ir)), want, "ir: {ty} {a} / {b}");
    }
    // The lowering refuses a fill of this size: only the tree evaluator has the value.
    let least = run("i64", "-9223372036854775808", "-1").0;
    assert_eq!(least, Some(-9223372036854775808.0));
}
