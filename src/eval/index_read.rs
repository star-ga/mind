// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `receiver[index]` in the tree-walking evaluator.
//!
//! An array or tuple value (what `[a, b, c]` evaluates to) gives the element, with a bounds
//! check. Tensor and slice indexing need the handle table of the run time, so another receiver
//! is given back as it is.

use std::collections::HashMap;

use super::{EvalError, ExecMode, TensorEnvEntry, Value, eval_value_expr_mode};
use crate::ast::Node;

/// Is `node` a field of a variable? Reading it a second time runs no code.
fn is_field_of_variable(node: &Node) -> bool {
    match node {
        Node::FieldAccess { receiver, .. } => {
            matches!(&**receiver, Node::Lit(crate::ast::Literal::Ident(_), _))
                || is_field_of_variable(receiver)
        }
        Node::Paren(inner, _) => is_field_of_variable(inner),
        _ => false,
    }
}

pub(super) fn eval(
    receiver: &Node,
    index: &Node,
    env: &HashMap<String, Value>,
    tensor_env: &HashMap<String, TensorEnvEntry>,
    mode: ExecMode,
) -> Result<Value, EvalError> {
    let recv = eval_value_expr_mode(receiver, env, tensor_env, mode.clone())?;
    if !matches!(recv, Value::Tuple(_) | Value::Array(_)) {
        return Ok(recv);
    }
    let idx = match eval_value_expr_mode(index, env, tensor_env, mode.clone())? {
        Value::Int(i) => i,
        other => {
            return Err(EvalError::UnsupportedMsg(format!(
                "array index must be an integer, got {other:?}"
            )));
        }
    };
    let outside =
        |len: usize| EvalError::BoundsTrap(format!("array index {idx} out of bounds (len {len})"));
    match recv {
        Value::Tuple(mut items) => {
            // A fixed array is a value, so the one of a field is read again: the index may
            // have stored in it.
            if is_field_of_variable(receiver) {
                if let Value::Tuple(now) = eval_value_expr_mode(receiver, env, tensor_env, mode)? {
                    items = now;
                }
            }
            usize::try_from(idx)
                .ok()
                .and_then(|i| items.get(i).cloned())
                .ok_or_else(|| outside(items.len()))
        }
        // A shared dynamic-array run reads its CURRENT element, the way the compiled
        // `vec_get(handle, i)` re-reads the backing on every access.
        Value::Array(run) => usize::try_from(idx)
            .ok()
            .and_then(|i| run.get(i))
            .ok_or_else(|| outside(run.len())),
        other => Ok(other),
    }
}
