// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `lib.K` names the constant of `lib`, in lowering.
//!
//! The parser folds `lib.K` to the name `K`, so a constant, a parameter or a `let` of that name
//! in the reading module took its place: a silent wrong value. This pass writes the complete name
//! of the constant (`owned_consts`), after the string pass, which reads the bare one.

use crate::ast::{Literal, Module, Node, Span};
use crate::eval::closures::node_children_mut;
use crate::project::active_module_table::{
    exports,
    owned_consts::{key, owner_at},
    qualified_owner, two_modules,
};
use crate::project::module_table::members::constant_given;

/// `module` with each qualified constant by its complete name; `None` without one. A name that
/// its module does not declare is an error at its span: the reader may have one of that name.
pub(super) fn normalize(module: &Module) -> Result<Option<Module>, Span> {
    // Most qualifiers are those of a call.
    let reads = |node: &Node| matches!(node, Node::Lit(Literal::Ident(_), span) if qualified_owner(*span).is_some());
    let any = |item: &Node| crate::type_checker::nerve_walk::any(item, &reads);
    if module.spelling.call_qualifiers.is_empty() || !module.items.iter().any(any) {
        return Ok(None);
    }
    let mut out = module.clone();
    let mut any = false;
    for item in &mut out.items {
        complete(item, &mut any)?;
    }
    Ok(any.then_some(out))
}

fn complete(node: &mut Node, any: &mut bool) -> Result<(), Span> {
    match node {
        Node::Lit(Literal::Ident(name), span) => {
            if let Some(Some(owner)) = owner_at(*span) {
                // A constant of the module itself, or the one that it gives on.
                let declared = |owner: &str| {
                    let complete = key(owner, name);
                    crate::ir::module_const_value(&complete)
                        .is_some()
                        .then_some(complete)
                };
                let given = || constant_given(&owner, name).and_then(|owner| declared(&owner));
                if let Some(complete) = declared(&owner).or_else(given) {
                    *name = complete;
                    *any = true;
                } else if exports(&owner, name) == Some(false) {
                    return Err(*span);
                }
            } else if two_modules(*span) {
                // Never let a bare name stand for the constant of one of two modules.
                return Err(*span);
            }
            Ok(())
        }
        Node::FnDef(fd, _) => fd.body.iter_mut().try_for_each(|stmt| complete(stmt, any)),
        Node::Closure(data, _) => data
            .body
            .iter_mut()
            .try_for_each(|stmt| complete(stmt, any)),
        _ => node_children_mut(node)
            .into_iter()
            .try_for_each(|child| complete(child, any)),
    }
}
