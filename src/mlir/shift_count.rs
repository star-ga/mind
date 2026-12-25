// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The count of a 64 bit shift is the same on every machine.

use super::LoweringContext;
use crate::ir::{BinOp, ValueId};

impl LoweringContext {
    /// The right operand of `op`, masked to 63 for a shift. A count of 64 or more is poison in
    /// MLIR and LLVM and lowers in different ways (x86 masks it modulo 64, AArch64 gives zero).
    /// A count in range does not change, and no other operation gets a line.
    pub(super) fn shift_count(&mut self, op: BinOp, dst: ValueId, rhs: String) -> String {
        // `Shl` and `Shr` exist with the std surface only.
        #[cfg(feature = "std-surface")]
        if matches!(op, BinOp::Shl | BinOp::Shr) {
            let d = dst.0;
            self.emit_line(&format!("    %shm{d} = arith.constant 63 : i64"));
            self.emit_line(&format!("    %sha{d} = arith.andi {rhs}, %shm{d} : i64"));
            return format!("%sha{d}");
        }
        #[cfg(not(feature = "std-surface"))]
        let _ = (op, dst);
        rhs
    }
}
