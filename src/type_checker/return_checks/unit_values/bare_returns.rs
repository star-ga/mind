// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `return;` in a function with a result type: it gives the empty value of that type, as the
//! warning says. The lowering would give the value of the statement before it.

use crate::ast::{Node, Span, StructLitField};
use crate::eval::closures::{node_children_mut, node_children_ref};

/// Does a `return;` stand in `node`? A closure has its own result.
pub(super) fn stands_in(node: &Node) -> bool {
    match node {
        Node::Closure(..) | Node::FnDef(..) => false,
        Node::Return { value: None, .. } => true,
        _ => node_children_ref(node).into_iter().any(stands_in),
    }
}

/// Each `return;` in `node` gives `value`.
pub(super) fn give(node: &mut Node, value: &Node) {
    match node {
        Node::Closure(..) | Node::FnDef(..) => return,
        Node::Return { value: none, span } if none.is_none() => {
            *none = Some(Box::new(placed(value, *span)));
        }
        _ => {}
    }
    let parts = node_children_mut(node).into_iter();
    parts.for_each(|part| give(part, value));
}

/// `value` with each of its parts at `span`: the lowering names no place that is not in the text.
pub(super) fn placed(value: &Node, span: Span) -> Node {
    let list = |parts: &[Node]| parts.iter().map(|part| placed(part, span)).collect();
    match value {
        Node::Lit(literal, _) => Node::Lit(literal.clone(), span),
        Node::Tuple { elements, .. } => Node::Tuple {
            elements: list(elements),
            span,
        },
        Node::ArrayLit { elements, .. } => Node::ArrayLit {
            elements: list(elements),
            span,
        },
        Node::StructLit { name, fields, .. } => {
            let fields = fields.iter().map(|field| StructLitField {
                name: field.name.clone(),
                value: placed(&field.value, span),
                span,
            });
            Node::StructLit {
                name: name.clone(),
                fields: fields.collect(),
                span,
            }
        }
        Node::Call { callee, args, .. } => Node::Call {
            callee: callee.clone(),
            args: list(args),
            span,
        },
        other => other.clone(),
    }
}
