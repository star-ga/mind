// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two numbers in a loop with an attribute that its place decides: one above the largest `i64`
//! has the sign of its place, and one at the place of a `bool` is `n != 0`.
//
// Rust today; the MIND replacement is the loop pass of the self-hosted optimizer.

use crate::ast::{BinOp, Literal, Node, Param, Span, TypeAnn};
use crate::eval::closures::node_children_ref;

/// Does `node` hold a number above the largest `i64`? The tree has its 64 bits, which are a
/// negative `i64`, and the types of the program decide which of the two a bound or an operand is.
/// The closed forms compare and halve the bits, so the loop runs as written.
/// `-9223372036854775808` is an `i64`.
pub(super) fn has_open_sign(node: &Node) -> bool {
    match node {
        Node::Lit(Literal::Int(n), _) => *n < 0,
        Node::Neg { operand, .. } if is_least(operand) => false,
        _ => node_children_ref(node).into_iter().any(has_open_sign),
    }
}

/// Is `node` the literal 2^63, which a minus in front of it makes the smallest `i64`?
fn is_least(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_least(inner),
        Node::Lit(Literal::Int(n), _) => *n == i64::MIN,
        _ => false,
    }
}

/// `p = p != 0;` for each `bool` of `params`: what the parameter is for a number.
pub(super) fn truths(params: &[Param]) -> impl Iterator<Item = Node> + '_ {
    let truths = params
        .iter()
        .filter(|p| matches!(p.ty, TypeAnn::ScalarBool));
    truths.map(|p| as_truth(&p.name, p.span))
}

/// `name = name != 0;`: what a `bool` parameter is for a number.
fn as_truth(name: &str, span: Span) -> Node {
    let value = Node::Binary {
        op: BinOp::Ne,
        left: Box::new(Node::Lit(Literal::Ident(name.to_string()), span)),
        right: Box::new(Node::Lit(Literal::Int(0), span)),
        span,
    };
    Node::Assign {
        name: name.to_string(),
        value: Box::new(value),
        span,
    }
}
