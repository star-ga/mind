// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An assignment inside a `region` block to a variable outside it, for the lowering.
//!
//! The region instruction gives one value to the code after it, so `region { r = 7; }` left the
//! outer `r` as it was: a silent wrong value. A region that assigns one outer variable gives that
//! variable as its value: `r = region { r = 7; r };`. A region that assigns several, or that has
//! a value of its own too, is refused.

use crate::ast::{Literal, Module, Node, Span};
use crate::eval::closures::node_children_mut;
use crate::eval::operand_order::effects;

/// The module with these exits written out, or the span of a region that has too many.
pub(super) fn normalize(module: &Module) -> Result<Option<Module>, Span> {
    let mut any = false;
    for item in &module.items {
        any |= crate::type_checker::nerve_walk::any(item, &|n| matches!(n, Node::Region { .. }));
    }
    if !any {
        return Ok(None);
    }
    let mut out = module.clone();
    for item in &mut out.items {
        walk(item)?;
    }
    Ok(Some(out))
}

fn walk(node: &mut Node) -> Result<(), Span> {
    match node {
        Node::FnDef(fd, _) => return list(&mut fd.body, true),
        Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => return list(stmts, false),
        Node::While { cond, body, .. } => {
            walk(cond)?;
            return list(body, false);
        }
        Node::For { body, .. } | Node::ForEach { body, .. } => return list(body, false),
        Node::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            walk(cond)?;
            list(then_branch, false)?;
            return else_branch
                .as_mut()
                .map_or(Ok(()), |branch| list(branch, false));
        }
        _ => {}
    }
    for child in node_children_mut(node) {
        if matches!(child, Node::Region { .. }) && !effects(child).is_empty() {
            return Err(child.span());
        }
        walk(child)?;
    }
    Ok(())
}

/// Statements in order; the variables of a function end with its last one.
fn list(stmts: &mut [Node], function: bool) -> Result<(), Span> {
    let last = stmts.len().saturating_sub(1);
    for (at, stmt) in stmts.iter_mut().enumerate() {
        let Node::Region { body, span } = stmt else {
            walk(stmt)?;
            continue;
        };
        let span = *span;
        list(body, false)?;
        let has_value = !matches!(
            body.last(),
            Some(Node::Assign { .. } | Node::Let { .. } | Node::While { .. } | Node::For { .. })
        );
        let names = effects(stmt);
        if names.is_empty() || (at == last && function) {
            continue;
        }
        let mut names = names.into_iter();
        let (Some(name), None) = (names.next(), names.next()) else {
            return Err(span);
        };
        if at == last && has_value {
            return Err(span);
        }
        if let Node::Region { body, .. } = stmt {
            body.push(Node::Lit(Literal::Ident(name.clone()), span));
        }
        let value = Box::new(std::mem::replace(stmt, Node::Lit(Literal::Int(0), span)));
        *stmt = Node::Assign { name, value, span };
    }
    Ok(())
}
