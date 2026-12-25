// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A float field of a struct: its slot of 8 bytes holds the bits of the number as an `f64`.
//! An `f32` is widened on the way in and narrowed on the way out, both exact for an `f32`.

use super::struct_field_type;
use crate::ir::{IRModule, Instr, ValueId};

/// The width of field `idx` of `struct_name` when it is a float, also by an alias.
pub(crate) fn field_float(ir: &IRModule, struct_name: &str, idx: usize) -> Option<u32> {
    let ty = struct_field_type(ir, struct_name, idx);
    ty.and_then(super::super::scalar_float_cast_width)
}

/// `value` as the record holds it. An integer literal is made a number first; a value of the
/// field's width stays the same, a wider one is rounded to it.
pub(crate) fn to_slot(float: Option<u32>, value: ValueId, ir: &mut IRModule) -> ValueId {
    let steps: &[&str] = match float {
        Some(64) => &["__mind_conv_f64", "__mind_f64_to_bits"],
        Some(32) => &["__mind_conv_f32", "__mind_conv_f64", "__mind_f64_to_bits"],
        _ => &[],
    };
    steps
        .iter()
        .fold(value, |value, step| call(step, value, ir))
}

/// The number in the slot `loaded`, when the field is a float.
pub(crate) fn from_slot(float: Option<u32>, loaded: ValueId, ir: &mut IRModule) -> Option<ValueId> {
    let width = float?;
    let number = call("__mind_bits_to_f64", loaded, ir);
    Some(match width {
        32 => call("__mind_conv_f32", number, ir),
        _ => number,
    })
}

fn call(function: &str, value: ValueId, ir: &mut IRModule) -> ValueId {
    let next = ir.fresh();
    ir.instrs
        .push(Instr::legacy_call(next, function.to_string(), vec![value]));
    next
}
