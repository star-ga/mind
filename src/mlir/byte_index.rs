// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The bounds check in front of an access to a fixed `bytes[N]` buffer.

use std::rc::Rc;

use super::{Instr, LoweringContext, extern_narrow_args::adapt_call_args};
use crate::ir::IRModule;
use crate::ir::byte_index::{ByteIndexRows, ByteIndexTable};

/// The `bytes[N]` accesses by function (`IRModule::byte_index`), and the rows of
/// the function that is emitted now.
#[derive(Clone, Default)]
pub(super) struct ByteAccesses {
    table: Rc<ByteIndexTable>,
    rows: Rc<ByteIndexRows>,
}

impl ByteAccesses {
    pub(super) fn of_module(module: &IRModule) -> Self {
        let table = Rc::new(module.byte_index.clone());
        let rows = Rc::default();
        Self { table, rows }.of("")
    }

    /// With the rows of one function; `""` names the statements of the module.
    pub(super) fn of(&self, function: &str) -> Self {
        let rows = self.table.get(function).cloned().unwrap_or_default();
        Self {
            table: Rc::clone(&self.table),
            rows: Rc::new(rows),
        }
    }
}

impl LoweringContext {
    /// Emit `__mind_oob_check(index, N)`, the check of a fixed array, before the
    /// address of an access to a `bytes[N]` buffer. The check does not return for
    /// an index outside, so no load or store of the access runs. A constant index
    /// inside of 0..N has no check. A constant outside keeps it: the program stops
    /// when it reaches the access. An address that the compiler makes for itself
    /// (a kernel, a record field) has no row, and so no check.
    pub(super) fn emit_byte_index_check(&mut self, instr: &Instr) {
        let Instr::BinOp { dst, .. } = instr else {
            return;
        };
        let Some(&(index, len)) = self.byte_index.rows.get(dst) else {
            return;
        };
        if (self.const_i64_map.get(&index)).is_some_and(|c| (0..len).contains(c)) {
            return;
        }
        // A narrow index is widened with its sign, as in the address.
        let (at, _) = adapt_call_args(self, *dst, &[index], &["i64".to_string()]);
        self.extern_calls
            .insert(("__mind_oob_check".to_string(), 2));
        // One unsigned comparison finds a negative index too. The call stands on the
        // side that stops, so an access inside of the buffer makes no call.
        let (d, at) = (dst.0, &at[0]);
        self.emit_line(&format!("    %blen{d} = arith.constant {len} : i64"));
        self.emit_line(&format!(
            "    %bout{d} = arith.cmpi uge, {at}, %blen{d} : i64"
        ));
        self.emit_line(&format!("    scf.if %bout{d} {{"));
        self.emit_line(&format!(
            "      %bchk{d} = func.call @__mind_oob_check({at}, %blen{d}) : (i64, i64) -> i64"
        ));
        self.emit_line("    }");
    }
}
