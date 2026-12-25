// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The evaluator's tensor-scalar result: an integer element stays an integer,
//! and a comparison of a scalar tensor is a truth value.

use super::{EvalError, Value};
use crate::ast::BinOp;
use crate::eval::value::TensorVal;
use crate::types::DType;

/// The fill `value` as an element of `dtype`: an integer operation truncates
/// toward zero and wraps at the width. An operand that is not a whole number
/// leaves the value as it is.
pub(super) fn element(dtype: &DType, scalar: f64, value: f64) -> f64 {
    if scalar.fract() != 0.0 || !value.is_finite() {
        return value;
    }
    match dtype {
        DType::I32 => value as i64 as i32 as f64,
        DType::I64 => value.trunc(),
        _ => value,
    }
}

/// The value of `op` on a tensor and a scalar. A comparison of a tensor with no
/// dimension (the result of a full reduction) is 1 or 0, so that a condition
/// reads it; a tensor value in a condition is always true.
pub(super) fn result(op: BinOp, tensor: TensorVal) -> Result<Value, EvalError> {
    let compare = matches!(
        op,
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
    );
    if !compare || !tensor.shape.is_empty() {
        return Ok(Value::Tensor(tensor));
    }
    match tensor.fill {
        Some(fill) => Ok(Value::Int(i64::from(fill != 0.0))),
        None => Err(EvalError::UnsupportedMsg(
            "a comparison of a scalar tensor with no known value is not evaluated".into(),
        )),
    }
}

/// A comparison of two tensors with no dimension and known values is 1 or 0, as [`result`] makes
/// one against a number. `None`: any other operation on two tensors.
pub(super) fn of_scalars(op: BinOp, left: &TensorVal, right: &TensorVal) -> Option<Value> {
    if !left.shape.is_empty() || !right.shape.is_empty() {
        return None;
    }
    let (l, r) = (left.fill?, right.fill?);
    let holds = match op {
        BinOp::Lt => l < r,
        BinOp::Le => l <= r,
        BinOp::Gt => l > r,
        BinOp::Ge => l >= r,
        BinOp::Eq => l == r,
        BinOp::Ne => l != r,
        _ => return None,
    };
    Some(Value::Int(i64::from(holds)))
}
