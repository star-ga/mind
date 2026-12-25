// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A float beside a whole constant in a comparison: `match x { 2 => .. }` and `x == 2` where `x`
//! holds 2.0. The constant is compared as that float, as `mindc test` does it.

use super::{LoweringContext, ValueKind, select_arith_op};
use crate::ir::{BinOp, ValueId};
use crate::types::DType;

impl LoweringContext {
    /// Write the comparison `op` of a float and an integer constant. `false`: it is no such one,
    /// and nothing is written.
    pub(super) fn whole_compare(
        &mut self,
        op: BinOp,
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> bool {
        if !matches!(
            op,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
        ) {
            return false;
        }
        let float = |id: ValueId| match self.values.get(&id) {
            Some(ValueKind::ScalarF64) => Some(("f64", DType::F64)),
            Some(ValueKind::ScalarF32) => Some(("f32", DType::F32)),
            _ => None,
        };
        let whole = |id: ValueId| {
            self.const_i64_map.contains_key(&id)
                && matches!(self.values.get(&id), Some(ValueKind::ScalarI64))
        };
        let ((ty, dtype), left) = match (float(lhs), float(rhs)) {
            (Some(float), None) if whole(rhs) => (float, false),
            (None, Some(float)) if whole(lhs) => (float, true),
            _ => return false,
        };
        let (d, l, r) = (dst.0, lhs.0, rhs.0);
        let number = if left { l } else { r };
        self.emit_line(&format!(
            "    %whole{d} = arith.sitofp %{number} : i64 to {ty}"
        ));
        let (l, r) = if left {
            (format!("%whole{d}"), format!("%{r}"))
        } else {
            (format!("%{l}"), format!("%whole{d}"))
        };
        let compare = select_arith_op(op, &dtype);
        self.emit_line(&format!("    %{d} = {compare} {l}, {r} : {ty}"));
        // One bit, as each other comparison.
        self.values.insert(dst, ValueKind::ScalarI64);
        self.i1_values.insert(dst);
        true
    }
}
