// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Lowering behind a panic boundary, for the admission of the native lane.

use crate::ast::{Literal, Module, Node, TypeAnn};
use crate::eval::LoweringFailure;
use crate::eval::materialization::MaterializationRefusal;
use crate::ir::IRModule;

/// Is `n` a trait with no method? It has no code, and lowering has no rule for it.
pub(in crate::build::native_bridge) fn empty_trait(n: &Node) -> bool {
    matches!(n, Node::TraitDef { methods, .. } if methods.is_empty())
}

/// The elements of a constant list of texts. A text is a word in the lane, and the lowering that is
/// only checked has no value for the address of one.
fn texts(n: &mut Node) -> Option<&mut Vec<Node>> {
    match n {
        Node::Const {
            ty: Some(TypeAnn::Array { element, .. }),
            value,
            ..
        } if crate::ir::native_lane_profile::is_text(element) => match value.as_mut() {
            Node::ArrayLit { elements, .. } => Some(elements),
            _ => None,
        },
        _ => None,
    }
}

/// Lower behind a panic boundary: a lowering `panic!` becomes a refusal.
pub(super) fn lower_without_panicking(ast: &Module, path: &str) -> Result<IRModule, String> {
    // A trait with no method has no code. The lane fence judges its name.
    let mut ast = std::borrow::Cow::Borrowed(ast);
    if ast.items.iter().any(empty_trait) {
        ast.to_mut().items.retain(|n| !empty_trait(n));
    }
    if ast.items.iter().any(|n| {
        matches!(
            n,
            Node::Const {
                ty: Some(TypeAnn::Array { .. }),
                ..
            }
        )
    }) {
        for text in ast.to_mut().items.iter_mut().filter_map(texts).flatten() {
            if let Node::Lit(Literal::Str(_), at) = text {
                *text = Node::Lit(Literal::Int(0), *at);
            }
        }
    }
    match crate::eval::lower_to_ir_guarded(&ast, Default::default()) {
        Ok(ir) => Ok(ir),
        // The source fence of the lane names a method call by its own key.
        Err(LoweringFailure::Materialization(
            refusal @ MaterializationRefusal::UnresolvedMethodReceiver { .. },
        )) => Err(format!("`{path}`: {refusal}")),
        Err(LoweringFailure::Materialization(refusal)) => Err(format!(
            "`{path}`: {refusal} (lower.materialization_refused)"
        )),
        Err(refused) => Err(format!(
            "`{path}`: {refused} No artifact written. (lower.refused_construct)"
        )),
    }
}
