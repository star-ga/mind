// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Lowering behind a panic boundary, for the admission of the native lane.

use crate::ast::{Module, Node};
use crate::eval::materialization::MaterializationRefusal;
use crate::ir::IRModule;

/// Lower behind a panic boundary: a lowering `panic!` becomes a refusal.
pub(super) fn lower_without_panicking(ast: &Module, path: &str) -> Result<IRModule, String> {
    // A trait with no method has no code. The lane fence judges its name.
    let empty_trait = |n: &Node| matches!(n, Node::TraitDef { methods, .. } if methods.is_empty());
    let mut ast = std::borrow::Cow::Borrowed(ast);
    if ast.items.iter().any(empty_trait) {
        ast.to_mut().items.retain(|n| !empty_trait(n));
    }
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let lowered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::eval::lower_to_ir(&ast)
    }));
    std::panic::set_hook(previous);
    match lowered {
        Ok(Ok(ir)) => Ok(ir),
        // The source fence of the lane names a method call by its own key.
        Ok(Err(refusal @ MaterializationRefusal::UnresolvedMethodReceiver { .. })) => {
            Err(format!("`{path}`: {refusal}"))
        }
        Ok(Err(refusal)) => Err(format!(
            "`{path}`: {refusal} (lower.materialization_refused)"
        )),
        Err(payload) => {
            let why = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("(no message)");
            Err(format!(
                "`{path}`: lowering refused the program: {why} No artifact written. \
                 (lower.refused_construct)"
            ))
        }
    }
}
