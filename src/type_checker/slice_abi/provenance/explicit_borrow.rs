// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The handle fit of a value at a slice or owner boundary, bare (`x`) or as an
//! explicit borrow (`&x`, `&mut x`). MIND replacement: the same rule in the
//! slice-provenance pass of the self-hosted checker.

use super::super::{Env, HandleKind};
use super::{expr_kind, same_type};
use crate::ast::Node;

/// Whether `value` carries its own proven handle that fits `target`: the same
/// element type, and an owner or a mutable slice for a mutable target.
pub(super) fn proven_handle(target: &HandleKind, value: &Node, env: &Env) -> bool {
    expr_kind(value, env).as_ref().is_some_and(|source| {
        same_type(source.element(), target.element())
            && match target {
                HandleKind::Array(_) => matches!(source, HandleKind::Array(_)),
                HandleKind::Slice { mutable: false, .. } => true,
                HandleKind::Slice { mutable: true, .. } => matches!(
                    source,
                    HandleKind::Array(_) | HandleKind::Slice { mutable: true, .. }
                ),
            }
    })
}

/// Lowering passes `&x` as `x` (`eval/lower.rs`), so a borrow takes the handle
/// proof of `x` (never a literal's), narrowed: a borrow is never an owner, `&x`
/// never feeds `&mut [T]`, and `&mut x` needs a writable `x`.
pub(super) fn borrowed_handle(target: &HandleKind, value: &Node, env: &Env) -> bool {
    let Node::Ref { mutable, inner, .. } = value else {
        return false;
    };
    let fits = matches!(target, HandleKind::Slice { mutable: wants, .. } if *mutable || !*wants);
    let needs = HandleKind::Slice {
        mutable: *mutable,
        element: target.element().clone(),
    };
    fits && proven_handle(&needs, inner, env)
}

/// What the use check reads for a borrow `&x` of a proven handle: `x`, as
/// lowering does. Any other value is read as itself.
pub(in crate::type_checker::slice_abi) fn unborrow<'a>(value: &'a Node, env: &Env) -> &'a Node {
    match value {
        Node::Ref { inner, .. } if expr_kind(inner, env).is_some() => inner,
        _ => value,
    }
}
