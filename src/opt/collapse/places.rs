// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Where a loop stands: the statement lists that the rewrite goes to, the value of a list that
//! ends in a loop, and the annotated loops in the other places.

use super::{Ctx, E_COLLAPSE, int, is_collapse_for};
use crate::ast::{Node, Span};
use crate::eval::closures::node_children_ref;
use crate::opt::hidden_names::hidden;

/// Mutable references to every statement list a node owns.
pub(super) fn child_stmt_lists(node: &mut Node) -> Vec<&mut Vec<Node>> {
    match node {
        Node::FnDef(fd, _) => vec![&mut fd.body],
        Node::Block { stmts, .. } => vec![stmts],
        Node::For { body, .. } | Node::ForEach { body, .. } => vec![body],
        Node::If {
            then_branch,
            else_branch,
            ..
        } => match else_branch {
            Some(eb) => vec![then_branch, eb],
            None => vec![then_branch],
        },
        #[cfg(feature = "std-surface")]
        Node::While { body, .. } => vec![body],
        #[cfg(feature = "std-surface")]
        Node::Region { body, .. } => vec![body],
        _ => Vec::new(),
    }
}

/// Is `node` a loop? Its body gives no value.
pub(super) fn is_loop(node: &Node) -> bool {
    match node {
        Node::For { .. } | Node::ForEach { .. } => true,
        #[cfg(feature = "std-surface")]
        Node::While { .. } => true,
        _ => false,
    }
}

/// Does no statement of `rest` give the value of its list? A function that ends in a binding or
/// an assignment has the value of the statement in front of it.
pub(super) fn ends_without_value(rest: &[Node]) -> bool {
    matches!(
        rest.last(),
        None | Some(
            Node::Let { .. } | Node::LetTuple { .. } | Node::Assign { .. } | Node::Const { .. }
        )
    )
}

/// `for _ in 0..0 { }`
pub(super) fn empty_loop(sp: Span) -> Node {
    Node::For {
        var: hidden("mind_collapse_end", sp),
        start: Box::new(int(0, sp)),
        end: Box::new(int(0, sp)),
        body: Vec::new(),
        attrs: Vec::new(),
        span: sp,
        inclusive: false,
    }
}

/// The walk of `rewrite_node` goes to the statement lists of functions, blocks, branches and
/// loops. An annotated loop in another place (a method, a closure, an arm, a block that is a
/// value) stays, and `mindc check` says so.
pub(super) fn report_other_places(nodes: &[Node], ctx: &mut Ctx) {
    let mut left: Vec<&Node> = nodes.iter().rev().collect();
    while let Some(node) = left.pop() {
        if is_collapse_for(node) && !ctx.kept.contains(&node.span()) {
            ctx.runs(
                node.span(),
                E_COLLAPSE,
                "a loop in this place is not replaced",
            );
        }
        let children: Vec<&Node> = match node {
            Node::FnDef(function, _) => function.body.iter().collect(),
            Node::Closure(closure, _) => closure.body.iter().collect(),
            Node::ImplBlock { methods, .. } => methods.iter().collect(),
            other => node_children_ref(other),
        };
        left.extend(children.into_iter().rev());
    }
}
