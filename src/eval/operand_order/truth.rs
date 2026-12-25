// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `&&` and `||` with a right operand that assigns, as an `if` whose branches are truth values.

use crate::ast::{BinOp, Literal, LogicalOp, Node, Span};

/// `value == 1`: a truth value, true for 1 and false for 0.
pub(super) fn truth(value: i64, span: Span) -> Node {
    Node::Binary {
        op: BinOp::Eq,
        left: Box::new(Node::Lit(Literal::Int(value), span)),
        right: Box::new(Node::Lit(Literal::Int(1), span)),
        span,
    }
}

/// `a && b` as `if a { b } else { false }`, and `a || b` as `if a { true } else { b }`: the
/// right operand, which assigns, runs only when the left one does not decide.
pub(super) fn branches(node: &mut Node) {
    let span = node.span();
    let old = std::mem::replace(node, Node::Lit(Literal::Int(0), span));
    let Node::Logical {
        op, left, right, ..
    } = old
    else {
        *node = old;
        return;
    };
    let right = as_truth(*right);
    let (then, other) = match op {
        LogicalOp::And => (right, truth(0, span)),
        LogicalOp::Or => (truth(1, span), right),
    };
    *node = Node::If {
        cond: left,
        then_branch: vec![then],
        else_branch: Some(vec![other]),
        span,
    };
}

/// Is the value of `node` written as a truth value?
fn is_truth(node: &Node) -> bool {
    match node {
        Node::Binary { op, .. } => matches!(
            op,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
        ),
        Node::Logical { .. } => true,
        Node::Paren(inner, _) => is_truth(inner),
        Node::Block { stmts, .. } => stmts.last().is_some_and(is_truth),
        _ => false,
    }
}

/// The right operand of `&&` and `||` as a truth value: `a && 2` is 1, not 2.
fn as_truth(node: Node) -> Node {
    if is_truth(&node) {
        return node;
    }
    let span = node.span();
    Node::Binary {
        op: BinOp::Ne,
        left: Box::new(node),
        right: Box::new(Node::Lit(Literal::Int(0), span)),
        span,
    }
}
