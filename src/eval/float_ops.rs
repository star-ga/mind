// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Scalar float binary operators of the tree-walking evaluator.
//!
//! A float comparison is a `bool`: it yields the same `Value::Int(0 | 1)` an
//! integer comparison does, which is what every consumer of a condition
//! (`if`, `while`, `&&`, `||`, `!`, `assert`, match guards) reads. The compiled
//! path lowers it to an `i1` the same way. The evaluator used to return
//! `Value::Float(1.0 | 0.0)`: `&&`/`||` read that as false, `if` as true, and
//! `!` refused it. Comparisons are IEEE 754 ordered comparisons, so each is
//! false when an operand is NaN and `!=` is true; `-0.0 == 0.0`.

use crate::ast::{BinOp, TypeAnn};

use super::{EvalError, ExecMode, Node, TensorEnvEntry, Value, eval_value_expr_mode};

/// The bits of `x`. A NaN has one form, as in a built image (`mlir/canonical_nan.rs`).
fn canonical(x: f64) -> u64 {
    if x.is_nan() {
        0x7FF8_0000_0000_0000
    } else {
        x.to_bits()
    }
}

/// `__mind_f64_to_bits`, `__mind_bits_to_f64` and `sqrt`; `None` when `callee` is another function.
/// `sqrt` is a reserved name, and IEEE 754 rounds it one way, so it gives the bits of a built image.
pub(super) fn bits_call(
    callee: &str,
    args: &[Node],
    env: &std::collections::HashMap<String, Value>,
    tensor_env: &std::collections::HashMap<String, TensorEnvEntry>,
    mode: ExecMode,
) -> Option<Result<Value, EvalError>> {
    let ("__mind_f64_to_bits" | "__mind_bits_to_f64" | "sqrt", [arg]) = (callee, args) else {
        return None;
    };
    let value = eval_value_expr_mode(arg, env, tensor_env, mode);
    Some(value.and_then(|v| match (callee, v) {
        ("__mind_f64_to_bits", Value::Float(x)) => Ok(Value::Int(canonical(x) as i64)),
        ("sqrt", Value::Float(x)) => Ok(Value::Float(x.sqrt())),
        ("__mind_bits_to_f64", Value::Int(n)) => Ok(Value::Float(f64::from_bits(canonical(
            f64::from_bits(n as u64),
        )))),
        (_, other) => Err(EvalError::UnsupportedMsg(format!(
            "{callee}: {other:?} is not an operand of it"
        ))),
    }))
}

/// Evaluate `l op r` for two float scalars (an int operand is widened first).
pub(super) fn float_binary(op: BinOp, l: f64, r: f64) -> Result<Value, EvalError> {
    let truth = |b: bool| Ok(Value::Int(b as i64));
    match op {
        BinOp::Add => Ok(Value::Float(l + r)),
        BinOp::Sub => Ok(Value::Float(l - r)),
        BinOp::Mul => Ok(Value::Float(l * r)),
        // IEEE 754, as a built image: an infinity or a NaN, no stop.
        BinOp::Div => Ok(Value::Float(l / r)),
        BinOp::Mod => Ok(Value::Float(l % r)),
        BinOp::Lt => truth(l < r),
        BinOp::Le => truth(l <= r),
        BinOp::Gt => truth(l > r),
        BinOp::Ge => truth(l >= r),
        BinOp::Eq => truth(l == r),
        BinOp::Ne => truth(l != r),
    }
}

/// The declared width governs a float binding: a float bound at a declared `f32`
/// (a `let`, a parameter, a return) is the nearest `f32` (round to nearest even),
/// as the compiled `arith.truncf` gives. `Value::Float` holds an `f64`, so the
/// value is rounded through `f32` and widened back exactly. The elements of a
/// declared array of `f32` are rounded the same way. Any other value or declared
/// type is returned unchanged.
pub(super) fn declared_f32(ty: &TypeAnn, value: Value) -> Value {
    match value {
        // The rounding `x as f32` gives in the `Node::As` arm.
        Value::Float(x) if is_declared_f32(ty) => Value::Float(x as f32 as f64),
        Value::Tuple(items) => match element_of(ty) {
            Some(elem) => {
                let round = |item| declared_f32(&elem, item);
                Value::Tuple(items.into_iter().map(round).collect())
            }
            None => Value::Tuple(items),
        },
        other => other,
    }
}

/// The element type of a declared array, slice or `array<T>`, also by an alias.
fn element_of(ty: &TypeAnn) -> Option<TypeAnn> {
    #[cfg(feature = "std-surface")]
    let ty = &super::type_aliases::resolve_active(ty);
    match ty {
        TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => {
            Some((**element).clone())
        }
        TypeAnn::Generic { name, args } if name == "array" => args.first().cloned(),
        _ => None,
    }
}

/// Is `ty` an `f32`, or an array of them?
pub(super) fn holds_f32(ty: &TypeAnn) -> bool {
    is_declared_f32(ty) || element_of(ty).is_some_and(|elem| holds_f32(&elem))
}

/// Is the declared type `f32`, also by an alias?
pub(super) fn is_declared_f32(ty: &TypeAnn) -> bool {
    #[cfg(feature = "std-surface")]
    let ty = &super::type_aliases::resolve_active(ty);
    super::float_cast_target(ty) == Some(32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(v: Result<Value, EvalError>) -> i64 {
        match v {
            Ok(Value::Int(n)) => n,
            other => panic!("expected an Int truth value, got {other:?}"),
        }
    }

    #[test]
    fn comparisons_are_int_truth_values() {
        assert_eq!(int(float_binary(BinOp::Ge, 3.0, 1.0)), 1);
        assert_eq!(int(float_binary(BinOp::Le, 3.0, 1.0)), 0);
        assert_eq!(int(float_binary(BinOp::Lt, 1.0, 3.0)), 1);
        assert_eq!(int(float_binary(BinOp::Gt, 1.0, 3.0)), 0);
        assert_eq!(int(float_binary(BinOp::Eq, -0.0, 0.0)), 1);
        assert_eq!(int(float_binary(BinOp::Ne, 2.5, 2.5)), 0);
    }

    #[test]
    fn nan_comparisons_follow_ieee_754() {
        for op in [BinOp::Lt, BinOp::Le, BinOp::Gt, BinOp::Ge, BinOp::Eq] {
            assert_eq!(int(float_binary(op, f64::NAN, 1.0)), 0, "{op:?}");
        }
        assert_eq!(int(float_binary(BinOp::Ne, f64::NAN, f64::NAN)), 1);
    }

    #[test]
    fn arithmetic_stays_float_and_division_by_zero_follows_ieee_754() {
        assert_eq!(
            float_binary(BinOp::Add, 1.5, 2.0).unwrap(),
            Value::Float(3.5)
        );
        assert_eq!(
            float_binary(BinOp::Mod, 7.0, 4.0).unwrap(),
            Value::Float(3.0)
        );
        assert_eq!(
            float_binary(BinOp::Div, 1.0, 0.0).unwrap(),
            Value::Float(f64::INFINITY)
        );
        assert!(matches!(
            float_binary(BinOp::Mod, 1.0, 0.0),
            Ok(Value::Float(x)) if x.is_nan()
        ));
    }
}
