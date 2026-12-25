// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `return` of a user fn body (P0d): it ends the frame of each `region` around it
//! (`region_frames`), then gives the value at its ABI width.

use super::{LoweringContext, MlirLowerError, ValueKind};
use crate::ir::ValueId;

impl LoweringContext {
    /// `return %v`: close every region frame of the fn first, then return the
    /// value at its ABI width.
    pub(super) fn emit_return(&mut self, value: &Option<ValueId>) -> Result<(), MlirLowerError> {
        self.end_frames(0);
        match value {
            // A bare comparison result is `i1`; widen to the i64 ABI slot.
            Some(v) if self.i1_values.contains(v) => {
                self.emit_line(&format!("    %bext{0} = arith.extui %{0} : i1 to i64", v.0));
                self.emit_line(&format!("    return %bext{} : i64", v.0));
            }
            // Tensor return: emit the value's real tensor type (the scalar
            // narrow-int reconciliation below does not apply). The build
            // pipeline's one-shot-bufferize{bufferize-function-boundaries}
            // converts the by-value tensor boundary to a memref out-param at
            // the C ABI. The fn's declared `-> tensor<..>` slot already matches
            // (type_ann_to_abi_mlir), so this is well-typed.
            Some(v) if matches!(self.values.get(v), Some(ValueKind::Tensor { .. })) => {
                self.return_tensor(*v)?;
            }
            // RFC 0012 §5.1 + NARROW-INT ABI: return the value at its real
            // ABI width (`f64`/`f32`, `i32`, else the i64 slot), then reconcile
            // against the declared return slot (`fn_ret_abi`): the declared
            // width governs, so an i64 value into `-> i32` is `arith.trunci`
            // (exactly `as i32`), an f64 value into `-> f32` is `arith.truncf`
            // (exactly `as f32`), and a narrow value into `-> i64` is
            // `extsi`/`extui`-widened. i64 fns: the reconcile is a no-op.
            Some(v) => {
                let val_ty = match self.values.get(v) {
                    Some(ValueKind::ScalarF64) => "f64",
                    Some(ValueKind::ScalarF32) => "f32",
                    Some(ValueKind::ScalarI32) | Some(ValueKind::ScalarU32) => "i32",
                    _ => "i64",
                };
                let ret = &*self.fn_ret_abi.clone().unwrap_or(val_ty.into());
                if (ret, val_ty) == ("i32", "i64") || (ret, val_ty) == ("f32", "f64") {
                    let op = if ret == "f32" { "truncf" } else { "trunci" };
                    self.emit_line(&format!(
                        "    %nret{0} = arith.{op} %{0} : {val_ty} to {ret}",
                        v.0
                    ));
                    self.emit_line(&format!("    return %nret{} : {ret}", v.0));
                } else if ret == "i64" && val_ty == "i32" {
                    let ext = if matches!(self.values.get(v), Some(ValueKind::ScalarU32)) {
                        "extui"
                    } else {
                        "extsi"
                    };
                    self.emit_line(&format!(
                        "    %nret{0} = arith.{1} %{0} : i32 to i64",
                        v.0, ext
                    ));
                    self.emit_line(&format!("    return %nret{} : i64", v.0));
                } else {
                    self.emit_line(&format!("    return %{} : {}", v.0, val_ty));
                }
            }
            // Each function gives a slot, so a `return` without a value gives a zero in it.
            None => match self.fn_ret_abi.clone() {
                Some(ret) => {
                    let zero = if ret.starts_with('f') { "0.0" } else { "0" };
                    let name = format!("%ret_zero_{}", self.while_label);
                    self.while_label += 1;
                    self.emit_line(&format!("    {name} = arith.constant {zero} : {ret}"));
                    self.emit_line(&format!("    return {name} : {ret}"));
                }
                None => self.emit_line("    return"),
            },
        }
        Ok(())
    }
}
