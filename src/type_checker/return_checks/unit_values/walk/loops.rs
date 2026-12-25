// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The loops and the conditions that do not come to an end.

use crate::ast::{BinOp, Literal, Node};
use crate::type_checker::nerve_walk::for_each_child;

/// Does a loop with this condition and this body come to no end?
pub(super) fn is_endless(cond: &Node, body: &[Node]) -> bool {
    is_always_true(cond) && !body.iter().any(breaks)
}

/// The condition of an `assert` that always stops: `false`, `0`.
pub(super) fn is_false(cond: &Node) -> bool {
    match cond {
        Node::Paren(inner, _) => is_false(inner),
        _ => matches!(cond, Node::Lit(Literal::Int(0), _)),
    }
}

/// The condition of an endless loop: `loop`, `while true`, `while 1 == 1`.
fn is_always_true(cond: &Node) -> bool {
    let int = |n: &Node| match n {
        Node::Lit(Literal::Int(v), _) => Some(*v),
        _ => None,
    };
    match cond {
        Node::Paren(inner, _) => is_always_true(inner),
        Node::Binary {
            op: BinOp::Eq,
            left,
            right,
            ..
        } => int(left).is_some() && int(left) == int(right),
        _ => int(cond).is_some_and(|v| v != 0),
    }
}

/// Is there a `break` in `node` that ends the loop around it?
fn breaks(node: &Node) -> bool {
    let mut found = matches!(node, Node::Break { .. });
    match node {
        Node::While { .. } | Node::For { .. } | Node::ForEach { .. } => {}
        _ => for_each_child(node, &mut |c| found = found || breaks(c)),
    }
    found
}

/// Is there a `?` in `node`? It goes back to the caller.
pub(super) fn tries(node: &Node) -> bool {
    let mut found = matches!(node, Node::Try { .. });
    for_each_child(node, &mut |c| found = found || tries(c));
    found
}
