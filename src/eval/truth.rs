// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What counts as true in a condition: one rule for `if`, `while`, `assert`, `&&`, `||`, `!`, a
//! match guard and the value form of `if`.
//!
//! A number is false when it is 0. A written tuple of one element is its element, at any depth, as
//! in a build; the check takes the same form (`written`).

use std::collections::HashMap;

use crate::ast::Node;

use super::autodiff::TensorEnvEntry;
use super::{EvalError, ExecMode, Value, enum_cmp, eval_value_expr_mode};

/// A written condition as it runs: `(c,)` is `c`, also in parentheses.
pub(crate) fn written(node: &Node) -> &Node {
    match node {
        Node::Tuple { elements, .. } if elements.len() == 1 => written(&elements[0]),
        Node::Paren(inner, _) => {
            let seen = written(inner);
            // Parentheses around no such tuple stay, with their place in a message.
            if std::ptr::eq(seen, &**inner) {
                node
            } else {
                seen
            }
        }
        _ => node,
    }
}

/// Is `node` the written unit `()`? It is false, as in a build. Its value here is that of an empty
/// list, which is true, so the written form decides.
pub(super) fn is_unit(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_unit(inner),
        Node::Tuple { elements, .. } => elements.is_empty(),
        _ => false,
    }
}

/// Does the condition `cond` hold?
pub(super) fn of(
    cond: &Node,
    env: &HashMap<String, Value>,
    tensor_env: &HashMap<String, TensorEnvEntry>,
    mode: ExecMode,
) -> Result<bool, EvalError> {
    let cond = written(cond);
    Ok(!is_unit(cond) && holds(eval_value_expr_mode(cond, env, tensor_env, mode)?)?)
}

/// `!operand`: 1 when a number is 0, else 0. A value that is no number is an error here, as is a
/// list: the lowerer asks `operand == 0`, and the interpreter gives what the codegen gives.
pub(super) fn not(
    operand: &Node,
    env: &HashMap<String, Value>,
    tensor_env: &HashMap<String, TensorEnvEntry>,
    mode: ExecMode,
) -> Result<Value, EvalError> {
    match eval_value_expr_mode(written(operand), env, tensor_env, mode)? {
        Value::Int(n) => Ok(Value::Int((n == 0) as i64)),
        value @ Value::Enum { .. } => Ok(Value::Int(!enum_cmp::holds(value)? as i64)),
        other => Err(EvalError::UnsupportedMsg(format!(
            "cannot apply `!` to {:?}",
            other
        ))),
    }
}

/// Does `value` hold as a condition?
pub(super) fn holds(value: Value) -> Result<bool, EvalError> {
    match value {
        Value::Float(f) => Ok(f != 0.0),
        // A tuple of one and an array of one are one value here. Both readings agree when the
        // element holds; else the tuple is false and the handle of the array is true.
        Value::Tuple(mut one) if one.len() == 1 => match holds(one.remove(0)) {
            Ok(true) => Ok(true),
            _ => Err(EvalError::UnsupportedMsg(
                "a list of one false value is no truth value: write a comparison".into(),
            )),
        },
        // An integer, an enum by its number, or a handle, which is not 0 in a build.
        value => enum_cmp::holds(value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(value: Value) -> Value {
        Value::Tuple(vec![value])
    }

    #[test]
    fn a_number_is_false_when_it_is_zero() {
        assert!(!holds(Value::Int(0)).unwrap());
        assert!(holds(Value::Int(2)).unwrap());
        assert!(!holds(Value::Float(0.0)).unwrap());
        assert!(holds(Value::Float(0.5)).unwrap());
    }

    #[test]
    fn a_run_of_one_is_never_taken_as_true_for_a_false_element() {
        assert!(holds(one(one(Value::Int(1)))).unwrap());
        assert!(holds(one(Value::Int(0))).is_err());
        assert!(holds(one(one(Value::Int(0)))).is_err());
    }
}
