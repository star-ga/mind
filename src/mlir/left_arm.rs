// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An arm of an `if` that every way leaves, such as one that ends in an `if` with a `return` in both
//! branches. Its block still jumps to the merge, but that jump never runs, so the arm has no say
//! about the type of the merged value: a `return u` of a `u64` in it took the sign of an `i64`.

use super::{MlirLowerError, ValueKind, instr_is_block_terminator, mlir_type};
use crate::ir::Instr;
use std::fmt::Write;

/// Does every way through `instrs` leave the list?
fn leaves(instrs: &[Instr]) -> bool {
    instrs.iter().any(|instr| match instr {
        Instr::If {
            then_instrs,
            else_instrs,
            ..
        } => leaves(then_instrs) && leaves(else_instrs),
        Instr::Region { body, .. } => leaves(body),
        other => instr_is_block_terminator(other),
    })
}

/// Give the column `at` of an arm that every way leaves the kind of the live arm, and a value of that
/// kind for the jump that never runs. `ended`: the block of the arm has no jump at all, so the
/// merge knows that already.
pub(super) fn take_live(
    arms: (&[Instr], &[Instr]),
    ended: (bool, bool),
    kinds: (&mut ValueKind, &mut ValueKind),
    values: (&mut String, &mut String),
    buffers: (&mut String, &mut String),
    at: &str,
) -> Result<(), MlirLowerError> {
    if kinds.0 == kinds.1 || ended.0 || ended.1 {
        return Ok(());
    }
    let (dead, live, value, buffer) = match (leaves(arms.0), leaves(arms.1)) {
        (true, false) => (kinds.0, kinds.1, values.0, buffers.0),
        (false, true) => (kinds.1, kinds.0, values.1, buffers.1),
        _ => return Ok(()),
    };
    let ty = mlir_type(live)?;
    if mlir_type(dead)? != ty {
        let zero = match live {
            ValueKind::ScalarF64 | ValueKind::ScalarF32 => "0.0",
            ValueKind::ScalarBool => "false",
            ValueKind::ScalarI64
            | ValueKind::ScalarU64
            | ValueKind::ScalarI32
            | ValueKind::ScalarU32 => "0",
            // The merge judges an array beside a number by itself (`if_value`).
            _ => return Ok(()),
        };
        *value = format!("%left_{at}");
        let typed = if zero == "false" {
            ""
        } else {
            &format!(" : {ty}")
        };
        writeln!(buffer, "    {value} = arith.constant {zero}{typed}")
            .expect("write to string cannot fail");
    }
    *dead = live.clone();
    Ok(())
}
