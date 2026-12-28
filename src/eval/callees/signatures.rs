// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The signatures that a lowered module holds for its calls.

use std::collections::BTreeSet;

use super::ACTIVE;
use crate::ast::TypeAnn;
use crate::ir::IRModule;

/// Register the signatures of the own functions in `ir` (RFC 0012 §5.1) for the `func.call` of
/// each. Std and the other files have more than a thousand, so [`register_called`] adds the ones
/// that a call names when all calls are known, and [`signature_in`] reads them before that.
pub(in crate::eval) fn register(ir: &mut IRModule) {
    let table = ACTIVE.with(|active| active.borrow().clone());
    let signatures = table.functions.own().filter_map(|(name, callee)| {
        let signature = (callee.params.clone(), callee.ret.clone());
        (callee.type_params.is_empty()).then(|| (name.clone(), signature))
    });
    ir.fn_signatures.extend(signatures);
    ir.reads_callees = true;
}

/// The signature of the function `name` for a call in `ir`: one that `ir` declares, or one of
/// another file or of std. A branch has none.
pub(in crate::eval) fn signature_in(
    ir: &IRModule,
    name: &str,
) -> Option<(Vec<TypeAnn>, Option<TypeAnn>)> {
    let known = ir.fn_signatures.get(name).cloned();
    known.or_else(|| {
        let table = ir
            .reads_callees
            .then(|| ACTIVE.with(|active| active.borrow().clone()))?;
        let callee = table.functions.get(name)?;
        (callee.type_params.is_empty()).then_some((callee.params, callee.ret))
    })
}

/// Add the signature of each function of another file and of std that a call of `ir` names.
pub(in crate::eval) fn register_called(ir: &mut IRModule, called: &BTreeSet<String>) {
    for name in called {
        if let Some(signature) = signature_in(ir, name) {
            ir.fn_signatures.entry(name.clone()).or_insert(signature);
        }
    }
}
