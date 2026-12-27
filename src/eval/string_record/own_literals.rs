// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A String literal that a push can reach, in the evaluator.
//!
//! memory.md: each evaluation of a literal makes a new record. The evaluator
//! holds a literal as a plain text value, which has no record to change. In a
//! module that pushes onto a string, a literal that goes into a binding, a
//! field, an array element or a result becomes `__mind_string_record("..")`,
//! the same call that the MLIR build puts there. An argument of a call needs
//! none: a `string` or `String` parameter gets a record when it is bound. A
//! module without a push is evaluated as written, with one name for a list (`lists`), as in a
//! build.

use std::collections::BTreeSet;

use crate::ast::{Literal, Module, Node, TypeAnn};
use crate::eval::closures::node_children_mut;
use crate::eval::slice_abi::lists;
use crate::type_checker::nerve_walk;

pub(super) const RECORD_FN: &str = "__mind_string_record";

/// `module` with `array<T>` for `Vec<T>` and a record behind each such literal; `None` when it
/// has none of both.
pub(super) fn own_literals(module: &Module) -> Option<Module> {
    let listed = lists::normalize(module);
    records(listed.as_ref().unwrap_or(module)).or(listed)
}

fn records(module: &Module) -> Option<Module> {
    if !module
        .items
        .iter()
        .any(|item| nerve_walk::any(item, &pushes))
    {
        return None;
    }
    let mut texts = BTreeSet::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            if let Node::Const { name, value, .. } = node {
                if matches!(**value, Node::Lit(Literal::Str(_), _)) {
                    texts.insert(name.clone());
                }
            }
        });
    }
    let mut own = module.clone();
    own.items.iter_mut().for_each(|item| slots(item, &texts));
    Some(own)
}

fn pushes(node: &Node) -> bool {
    let Node::Call { callee, .. } = node else {
        return false;
    };
    let name = callee.rsplit("::").next().unwrap_or(callee);
    matches!(
        name,
        "string_push_byte" | "string_push_str" | "string_push_i64"
    )
}

/// Wrap the literals in every slot under `node`. `texts` are the names of the
/// constants that hold a string literal.
fn slots(node: &mut Node, texts: &BTreeSet<String>) {
    match node {
        Node::Let { value, .. }
        | Node::Assign { value, .. }
        | Node::FieldAssign { value, .. }
        | Node::IndexAssign { value, .. } => own(value, texts),
        Node::Return {
            value: Some(value), ..
        } => own(value, texts),
        Node::StructLit { fields, .. } => {
            fields.iter_mut().for_each(|f| own(&mut f.value, texts));
        }
        Node::ArrayLit { elements, .. } | Node::Tuple { elements, .. } => {
            elements.iter_mut().for_each(|e| own(e, texts));
        }
        Node::FnDef(function, _) => {
            if matches!(&function.ret_type, Some(TypeAnn::Named(n)) if n == "String" || n == "string")
            {
                function
                    .body
                    .last_mut()
                    .into_iter()
                    .for_each(|n| own(n, texts));
            }
            function.body.iter_mut().for_each(|n| slots(n, texts));
        }
        Node::Closure(closure, _) => closure.body.iter_mut().for_each(|n| slots(n, texts)),
        _ => {}
    }
    for child in node_children_mut(node) {
        slots(child, texts);
    }
}

/// Wrap `node` when it is a literal, else the values it can give.
fn own(node: &mut Node, texts: &BTreeSet<String>) {
    let text_span = match node {
        Node::Lit(Literal::Str(_), span) => Some(*span),
        Node::Lit(Literal::Ident(name), span) if texts.contains(name) => Some(*span),
        _ => None,
    };
    if let Some(span) = text_span {
        return wrap(node, span);
    }
    match node {
        Node::Paren(inner, _) => own(inner, texts),
        Node::Block { stmts, .. } => stmts.last_mut().into_iter().for_each(|n| own(n, texts)),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            for branch in [Some(then_branch), else_branch.as_mut()]
                .into_iter()
                .flatten()
            {
                branch.last_mut().into_iter().for_each(|n| own(n, texts));
            }
        }
        Node::Match { arms, .. } => arms.iter_mut().for_each(|a| own(&mut a.body, texts)),
        _ => {}
    }
}

fn wrap(node: &mut Node, span: crate::ast::Span) {
    let text = std::mem::replace(node, Node::Lit(Literal::Int(0), span));
    *node = Node::Call {
        callee: RECORD_FN.to_string(),
        args: vec![text],
        span,
    };
}
