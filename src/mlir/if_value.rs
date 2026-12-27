// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Two value columns of an `if`: one that nothing reads, and one of two signs.

use super::ValueKind;
use std::fmt::Write;

/// The kind and the two edge values for an array in one branch and a number in
/// the other. A value that is read has one type, so this is the value of a
/// branch that ends in a statement, which has none. A branch that returns
/// passes nothing and the other one decides; else both edges pass a zero.
/// `None` for any other pair, and for a column behind the first: those carry
/// variables.
pub(super) fn unread(
    kinds: (&ValueKind, &ValueKind),
    values: (&str, &str),
    buffers: (&mut String, &mut String),
    returns: (bool, bool),
    (lbl, column): (usize, usize),
) -> Option<(ValueKind, String, String)> {
    let array = |k: &ValueKind| matches!(k, ValueKind::Tensor { .. });
    if column != 0 || array(kinds.0) == array(kinds.1) {
        return None;
    }
    let kept = |k: &ValueKind| Some((k.clone(), values.0.to_string(), values.1.to_string()));
    match returns {
        (true, _) => kept(kinds.1),
        (_, true) => kept(kinds.0),
        _ => {
            let zero = |out: &mut String, edge: &str| {
                let name = format!("%munread_{lbl}_{edge}");
                writeln!(out, "    {name} = arith.constant 0 : i64")
                    .expect("write to string cannot fail");
                name
            };
            let then_zero = zero(buffers.0, "t");
            Some((ValueKind::ScalarI64, then_zero, zero(buffers.1, "e")))
        }
    }
}

/// An `i32` in one branch and a `u32` in the other, both live: each widens by its own sign, as the
/// two do beside each other in a calculation. `None` for any other pair.
pub(super) fn two_signs(
    kinds: (&ValueKind, &ValueKind),
    values: (&str, &str),
    buffers: (&mut String, &mut String),
    returns: (bool, bool),
    (lbl, column): (usize, usize),
) -> Option<(ValueKind, String, String)> {
    let extension = |kind: &ValueKind| match kind {
        ValueKind::ScalarI32 => Some("extsi"),
        ValueKind::ScalarU32 => Some("extui"),
        _ => None,
    };
    let (of_then, of_else) = (extension(kinds.0)?, extension(kinds.1)?);
    if of_then == of_else || returns != (false, false) {
        return None;
    }
    let widen = |out: &mut String, op: &str, value: &str, edge: &str| {
        let name = format!("%mwide_{lbl}_{column}_{edge}");
        writeln!(out, "    {name} = arith.{op} {value} : i32 to i64")
            .expect("write to string cannot fail");
        name
    };
    let then_value = widen(buffers.0, of_then, values.0, "t");
    let else_value = widen(buffers.1, of_else, values.1, "e");
    Some((ValueKind::ScalarI64, then_value, else_value))
}
