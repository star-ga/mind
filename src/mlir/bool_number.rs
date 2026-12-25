// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `bool` that is used as a number is a number of 64 bits, with a cast or
//! without one. The result of the cast kept the kind `bool`, and so does a
//! `bool` bound to an integer name, so the next operation ran at 1 bit:
//! `n + m` of two true gave 0. A name that a loop carries is such a name.

use super::super::{LoweringContext, ValueKind, loop_carry_mlir_type};
use crate::ir::{BinOp, ValueId};

impl LoweringContext {
    /// The cast of the `bool` value `src` into `dst`. A comparison or a bit
    /// operation holds one bit and is widened with zeros. A parameter or a
    /// loaded field already holds 0 or 1 in 64 bits.
    pub(in super::super) fn bool_as_number(&mut self, dst: ValueId, src: ValueId, unsigned: bool) {
        let (d, s) = (dst.0, src.0);
        if self.i1_values.contains(&src) {
            self.emit_line(&format!("    %{d} = arith.extui %{s} : i1 to i64"));
        } else {
            self.emit_line(&format!("    %{d} = arith.bitcast %{s} : i64 to i64"));
        }
        let kind = if unsigned {
            ValueKind::ScalarU64
        } else {
            ValueKind::ScalarI64
        };
        self.values.insert(dst, kind);
    }

    /// The MLIR type of each value that a loop carries, from the value before the loop. A loop
    /// is a merge, so a carried `bool` is a number of 64 bits, as after an `if`: its name can
    /// hold any number in the loop, and at one bit 3 and 5 are equal. Also returns the values
    /// that were a `bool`, which get that kind back after the loop.
    pub(in super::super) fn carry_types(
        &mut self,
        starts: impl Iterator<Item = ValueId>,
    ) -> (Vec<String>, Vec<ValueId>) {
        let mut bools = Vec::new();
        let types = starts
            .map(|id| {
                if matches!(self.values.get(&id), Some(ValueKind::ScalarBool)) {
                    self.values.insert(id, ValueKind::ScalarI64);
                    bools.push(id);
                }
                loop_carry_mlir_type(self.values.get(&id))
            })
            .collect();
        (types, bools)
    }

    /// Is `op` on these operands an operation on numbers, so that a `bool` in it
    /// is widened? `==`, `!=`, `&`, `|` and `^` stay as they are between two
    /// `bool` values, and between one bit and the constant 0 or 1. A `bool` held
    /// in 64 bits is compared in 64 bits with a constant.
    /// A shift has the width of its left operand.
    pub(in super::super) fn bool_number(&self, op: BinOp, lhs: ValueId, rhs: ValueId) -> bool {
        let is_bool = |id: ValueId| matches!(self.values.get(&id), Some(ValueKind::ScalarBool));
        if matches!(op, BinOp::Shl | BinOp::Shr) {
            return is_bool(lhs);
        }
        if !is_bool(lhs) && !is_bool(rhs) {
            return false;
        }
        let meets = |number: ValueId, bit: ValueId| {
            !is_bool(number)
                && (!self.i1_values.contains(&bit)
                    || !matches!(self.const_i64_map.get(&number), Some(0 | 1)))
        };
        !matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor
        ) || meets(lhs, rhs)
            || meets(rhs, lhs)
    }
}
