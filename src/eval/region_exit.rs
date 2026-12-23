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
use crate::eval::operand_order::HIDDEN;
use crate::eval::operand_order::assigned::{self, Of};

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

/// The outer variables that `region` assigns. A store in an element goes through the handle of
/// the array, so the code after the region reads it.
fn exits(region: &Node) -> Vec<String> {
    assigned::in_node(region, Of::Variable)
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
        if matches!(child, Node::Region { .. }) && !exits(child).is_empty() {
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
        let has_value = body.last().is_some_and(gives_value);
        let names = exits(stmt);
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
            give(body, &name, span);
        }
        let value = Box::new(std::mem::replace(stmt, Node::Lit(Literal::Int(0), span)));
        *stmt = Node::Assign { name, value, span };
    }
    Ok(())
}

/// Can the code around `stmt`, the last one of a list, read a value of it?
fn gives_value(stmt: &Node) -> bool {
    let last = |stmts: &[Node]| stmts.last().is_some_and(gives_value);
    match stmt {
        Node::Let { .. }
        | Node::LetTuple { .. }
        | Node::Assign { .. }
        | Node::IndexAssign { .. }
        | Node::FieldAssign { .. }
        | Node::While { .. }
        | Node::For { .. }
        | Node::ForEach { .. } => false,
        Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => last(stmts),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => else_branch
            .as_ref()
            .is_some_and(|other| last(then_branch) || last(other)),
        Node::Match { arms, .. } => arms.iter().any(|arm| gives_value(&arm.body)),
        _ => true,
    }
}

/// End the region `body` with the value that the outer variable `name` has in it. A `let` of
/// the same name hides that variable, so its value is read before the `let`.
fn give(body: &mut Vec<Node>, name: &str, span: Span) {
    let read = |name: &str| Node::Lit(Literal::Ident(name.to_string()), span);
    let hides = |stmt: &Node| match stmt {
        Node::Let { name: own, .. } => own == name,
        Node::LetTuple { names, .. } => names.iter().any(|own| own == name),
        _ => false,
    };
    let Some(at) = body.iter().position(hides) else {
        body.push(read(name));
        return;
    };
    // The value of the hiding `let` may still assign the outer variable: then it runs first.
    let mut at = at;
    if let Node::Let { value, .. } = &mut body[at]
        && exits(value).iter().any(|own| own == name)
    {
        let hidden = format!("{HIDDEN}exit");
        let run = std::mem::replace(&mut **value, read(&hidden));
        body.insert(at, bind(hidden, run, span));
        at += 1;
    }
    let exit = format!("__mind_exit_{name}");
    body.insert(at, bind(exit.clone(), read(name), span));
    body.push(read(&exit));
}

fn bind(name: String, value: Node, span: Span) -> Node {
    Node::Let {
        name,
        mutable: false,
        ann: None,
        value: Box::new(value),
        span,
    }
}
