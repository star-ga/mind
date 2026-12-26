// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a branch or a loop takes over from the function around it.

use std::rc::Rc;

#[cfg(feature = "std-surface")]
#[path = "bool_number.rs"]
mod bool_number;

use super::LoweringContext;
#[cfg(feature = "std-surface")]
use {
    super::{Unit, ValueKind},
    crate::ast::TypeAnn,
    crate::ir::{IRModule, Instr, ValueId},
};

/// What a value of the type `ty` holds: a borrow of a float is that float, as the call passes it.
#[cfg(feature = "std-surface")]
pub(super) fn held(ty: &TypeAnn) -> &TypeAnn {
    let TypeAnn::Ref { target, .. } = ty else {
        return ty;
    };
    match &**target {
        TypeAnn::ScalarF64 | TypeAnn::ScalarF32 => target,
        TypeAnn::Named(name) if name == "f64" => &TypeAnn::ScalarF64,
        TypeAnn::Named(name) if name == "f32" => &TypeAnn::ScalarF32,
        _ => ty,
    }
}

impl LoweringContext {
    /// Propagate the ENCLOSING function's ABI context (callee signatures,
    /// param/return kinds, declared return slot) into a freshly-created
    /// branch/loop sub-context. Without this a narrow early `return` inside the
    /// branch emits `return %x : i64` against an `-> i32` fn, and a user-fn call
    /// inside the branch defaults to the all-i64 call ABI — both mlir-opt type
    /// mismatches. i64-only fns carry all-`i64`/`ScalarI64` here, so the
    /// propagation is byte-identical for them.
    pub(super) fn inherit_fn_abi(&self, sub: &mut LoweringContext) {
        sub.fn_signatures = Rc::clone(&self.fn_signatures);
        sub.byte_index = self.byte_index.clone();
        sub.fn_param_kinds = Rc::clone(&self.fn_param_kinds);
        sub.fn_ret_kind = Rc::clone(&self.fn_ret_kind);
        sub.fn_ret_abi = self.fn_ret_abi.clone();
        sub.open_regions = self.open_regions;
        #[cfg(feature = "std-surface")]
        {
            sub.sealed = Rc::clone(&self.sealed);
            sub.narrow_arrays = self.narrow_arrays.clone();
        }
        // BOOL-ABI i1 TRACKING: seed the sub-context with the enclosing
        // context's physically-i1 set. The sub-contexts inherit `values`
        // (kinds) from the enclosing scope, but without this an OUTER
        // let-bound comparison consumed INSIDE the branch/loop/condition
        // (`let b = x == y; if b != 0 {..}`) loses its i1-ness — the
        // sub-context then emits an `: i64`-annotated op over the i1 SSA
        // value, which mlir-opt rejects ("'i64' vs 'i1'"). ADDITIVE: any
        // program whose sub-context consumed an outer i1 value as i64
        // previously FAILED verification, so no compiling artifact's bytes
        // change (keystone/canary unaffected). Sub-context discoveries still
        // bubble UP via the existing per-arm merge loops.
        sub.i1_values = self.i1_values.clone();
        sub.memory_addresses = self.memory_addresses.clone();
    }

    /// The text of one parameter in the signature of a function. C defines only
    /// the low byte of a `bool` argument: an entry that code outside can call
    /// (`sealed` is false) keeps one bit of the register, and the body reads it.
    #[cfg(feature = "std-surface")]
    pub(super) fn entry_param(
        &mut self,
        sealed: bool,
        id: ValueId,
        abi: &str,
        kind: &ValueKind,
    ) -> String {
        let n = id.0;
        if sealed || !matches!(kind, ValueKind::ScalarBool) {
            return format!("%{n}: {abi}");
        }
        self.emit_line(&format!("    %bone{n} = arith.constant 1 : i64"));
        self.emit_line(&format!("    %{n} = arith.andi %barg{n}, %bone{n} : i64"));
        format!("%barg{n}: {abi}")
    }

    /// Seals each function that this module defines and that no code outside can
    /// call. An imported function is not defined here, so it is not sealed.
    #[cfg(feature = "std-surface")]
    pub(super) fn seal(&mut self, module: &IRModule, unit: Unit) {
        if unit != Unit::Executable {
            return;
        }
        let defined = module.instrs.iter().filter_map(|i| match i {
            Instr::FnDef { name, .. } if !module.exports.contains(name) => Some(name.clone()),
            _ => None,
        });
        self.sealed = Rc::new(defined.collect());
    }

    /// Argument `i` of a call, when the entry of `callee` keeps one bit of it and
    /// its value is not known as 0 or 1: it goes in as `a != 0`, so each nonzero
    /// integer stays true. `None`: the argument goes as it is.
    #[cfg(feature = "std-surface")]
    pub(super) fn bool_argument(
        &mut self,
        callee: &str,
        dst: ValueId,
        i: usize,
        a: ValueId,
    ) -> Option<String> {
        let param = self.fn_param_kinds.get(callee).and_then(|k| k.get(i));
        if !matches!(param, Some(ValueKind::ScalarBool))
            || self.sealed.contains(callee)
            || self.i1_values.contains(&a)
        {
            return None;
        }
        let ty = match self.values.get(&a) {
            Some(ValueKind::ScalarF64 | ValueKind::ScalarF32) => return None,
            Some(ValueKind::ScalarI32 | ValueKind::ScalarU32) => "i32",
            _ => "i64",
        };
        let (n, a) = (format!("{}_{i}", dst.0), a.0);
        self.emit_line(&format!("    %bz{n} = arith.constant 0 : {ty}"));
        self.emit_line(&format!(
            "    %bc{n} = arith.cmpi \"ne\", %{a}, %bz{n} : {ty}"
        ));
        self.emit_line(&format!("    %ca{n} = arith.extui %bc{n} : i1 to i64"));
        Some(format!("%ca{n}"))
    }
}
