// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `vec_zeroed(n)` and the `array<T>` / `Vec<T>` slots of the evaluator.
//!
//! `vec_zeroed(n)` returns a NEW dynamic array record: `n` zero cells, length
//! `n`, capacity `n` (`std/vec.mind` is the definition, the runtime support
//! mirrors it). The evaluator models the record with the shared element run
//! ([`Value::Array`], see `record_store`), so the call gives the run at once:
//! its representation never depends on the slot that takes it. `n == 0` is
//! the empty run of `vec_new()`; `n < 0` and a size the arena cannot hold are
//! the allocation trap (the build exits 70).
//!
//! A slot declared as a dynamic array (`array<T>`, `Vec<T>`, a `type` alias
//! of one, a slice) that takes an array LITERAL takes a fresh run, as the
//! build makes a fresh std.vec handle. A float element type reads a zero cell
//! as `+0.0`: the only part that stays a slot matter.

use std::collections::HashMap;

use crate::ast::TypeAnn;

use super::value::ArrayBuf;
use super::{EvalError, Value, declared_width, interp_mem};

/// `vec_zeroed(n)`: a NEW run of `n` zero cells with capacity `n`.
pub(super) fn zeroed(n: i64) -> Result<Value, EvalError> {
    let fits = n.checked_mul(8).and_then(|b| usize::try_from(b).ok());
    match fits {
        Some(bytes) if bytes <= interp_mem::MEM_CAP_BYTES => {
            let len = bytes / 8;
            Ok(Value::Array(ArrayBuf::with_cap(
                vec![Value::Int(0); len],
                len,
            )))
        }
        _ => Err(EvalError::UnsupportedMsg(format!(
            "allocation trap: vec_zeroed({n}) is a negative or impossible size"
        ))),
    }
}

/// The element type of a dynamic array annotation (through a `type` alias)
/// or of a slice `&[T]` / `&mut [T]`; `None` for any other type.
fn element(ann: &TypeAnn) -> Option<TypeAnn> {
    match ann {
        TypeAnn::Slice { element, .. } => Some((**element).clone()),
        _ => super::slice_abi::resolved_dyn_array(ann),
    }
}

fn is_float(elem: &TypeAnn) -> bool {
    #[cfg(feature = "std-surface")]
    let elem = &super::type_aliases::resolve_active(elem);
    match elem {
        TypeAnn::ScalarF32 | TypeAnn::ScalarF64 => true,
        TypeAnn::Named(n) => matches!(n.as_str(), "f32" | "f64"),
        _ => false,
    }
}

/// Does the collection annotation `ann` hold float elements?
pub(super) fn has_float_elements(ann: &TypeAnn) -> bool {
    element(ann).is_some_and(|e| is_float(&e))
}

/// What a slot declared `ann` holds when it is given `value`: a literal
/// becomes a fresh run, a run of a float element type reads zeros as `+0.0`.
pub(super) fn adopt(ann: &TypeAnn, value: Value) -> Result<Value, EvalError> {
    let Some(elem) = element(ann) else {
        return Ok(value);
    };
    match value {
        // A literal is a fresh std.vec handle natively: one shared run, so a
        // `&mut [T]` callee's stores and a handle copy reach it.
        Value::Tuple(items) if !matches!(ann, TypeAnn::Slice { .. }) => {
            Ok(Value::Array(ArrayBuf::new(items)))
        }
        other => adopt_field(other, is_float(&elem)),
    }
}

/// A `let` binding: the declared type decides what the slot holds, then the
/// declared-width layer materialises it.
pub(super) fn bind_let(
    ann: &Option<TypeAnn>,
    name: &str,
    value: Value,
) -> Result<Value, EvalError> {
    let value = match ann {
        Some(ann) => adopt(ann, value)?,
        None => value,
    };
    declared_width::bind_let(ann, name, value)
}

/// A fn return: the declared return type decides, then the declared-width
/// layer materialises the value.
pub(super) fn narrow_return(
    ret: &Option<TypeAnn>,
    callee: &str,
    value: Value,
) -> Result<Value, EvalError> {
    let value = match ret {
        Some(ann) => adopt(ann, value)?,
        None => value,
    };
    declared_width::narrow_return(ret, callee, value)
}

/// A reassignment `a = [..]` carries no annotation: a variable that holds a
/// run binds a fresh handle (a fresh run).
pub(super) fn reassign(
    env: &HashMap<String, Value>,
    name: &str,
    value: Value,
) -> Result<Value, EvalError> {
    match value {
        Value::Tuple(items) if matches!(env.get(name), Some(Value::Array(_))) => {
            Ok(Value::Array(ArrayBuf::new(items)))
        }
        other => Ok(other),
    }
}

/// A slot known to hold a collection (a struct field declared `array<T>`):
/// a run of float elements reads its zero cells as `+0.0`.
pub(super) fn adopt_field(value: Value, float_elements: bool) -> Result<Value, EvalError> {
    if let (Value::Array(run), true) = (&value, float_elements) {
        for i in 0..run.len() {
            if run.get(i) == Some(Value::Int(0)) {
                run.set(i, Value::Float(0.0));
            }
        }
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn array_of(elem: TypeAnn) -> TypeAnn {
        TypeAnn::Generic {
            name: "Vec".to_string(),
            args: vec![elem],
        }
    }

    fn run_of(v: Value) -> ArrayBuf {
        match v {
            Value::Array(run) => run,
            other => panic!("expected a run, got {other:?}"),
        }
    }

    #[test]
    fn vec_zeroed_is_a_run_of_zeros_with_capacity_n() {
        let run = run_of(zeroed(3).unwrap());
        assert_eq!((run.items(), run.cap()), (vec![Value::Int(0); 3], 3));
        let empty = run_of(zeroed(0).unwrap());
        assert_eq!((empty.len(), empty.cap()), (0, 0));
        // Two `vec_zeroed(0)` values are two records.
        let other = run_of(zeroed(0).unwrap());
        other.push(Value::Int(5));
        assert_eq!((empty.len(), other.len(), other.cap()), (0, 1, 4));
    }

    #[test]
    fn a_negative_or_impossible_size_is_the_allocation_trap() {
        for n in [-1, i64::MIN, i64::MAX / 8 + 1, 1 << 40] {
            let err = zeroed(n).expect_err("an allocation trap");
            assert!(format!("{err}").contains("allocation trap"), "{n}: {err}");
        }
    }

    #[test]
    fn a_slot_takes_a_literal_as_a_fresh_run_and_keeps_a_run() {
        let lit = Value::Tuple(vec![Value::Int(1), Value::Int(2)]);
        let held = run_of(adopt(&array_of(TypeAnn::ScalarI64), lit.clone()).unwrap());
        assert_eq!(
            (held.items(), held.cap()),
            (vec![Value::Int(1), Value::Int(2)], 4)
        );
        assert!(matches!(
            adopt(&TypeAnn::ScalarI64, lit).unwrap(),
            Value::Tuple(_)
        ));
        let run = run_of(zeroed(2).unwrap());
        let again =
            run_of(adopt(&array_of(TypeAnn::ScalarI64), Value::Array(run.clone())).unwrap());
        assert!(again.set(1, Value::Int(9)));
        assert_eq!(run.get(1), Some(Value::Int(9)));
    }

    #[test]
    fn a_float_element_slot_reads_zero_as_float_zero() {
        let float_ty = array_of(TypeAnn::ScalarF64);
        assert!(
            has_float_elements(&float_ty) && !has_float_elements(&array_of(TypeAnn::ScalarI64))
        );
        let run = run_of(adopt(&float_ty, zeroed(2).unwrap()).unwrap());
        assert_eq!(run.items(), vec![Value::Float(0.0); 2]);
    }

    #[test]
    fn a_reassignment_binds_a_fresh_run_only_into_an_array_variable() {
        let env: HashMap<String, Value> = [
            ("held".to_string(), zeroed(1).unwrap()),
            ("plain".to_string(), Value::Int(5)),
        ]
        .into_iter()
        .collect();
        let lit = Value::Tuple(vec![Value::Int(1)]);
        assert!(matches!(
            reassign(&env, "held", lit.clone()).unwrap(),
            Value::Array(_)
        ));
        assert!(matches!(
            reassign(&env, "plain", lit).unwrap(),
            Value::Tuple(_)
        ));
    }
}
