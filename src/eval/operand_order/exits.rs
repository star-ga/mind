// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `break` and `continue` of one loop, and what runs in front of each of them.
//!
//! An exit belongs to the innermost loop whose body holds it. The condition of a `while` and the
//! range of a `for` are no part of that body, so an exit there leaves the loop around it.

use crate::ast::{BinOp, Literal, Node, Span, TypeAnn};
use crate::eval::closures::{node_children_mut, node_children_ref};

/// What takes the place of an exit; `None` leaves it.
type Rewrite<'a> = dyn Fn(&Node) -> Option<Vec<Node>> + 'a;

/// Run `step`, the next value of the counter, in front of each `continue` of the loop with this
/// `body`: the jump goes to the head of the loop and passes the step at the end of the body.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn step_first(body: &mut Vec<Node>, step: &Node) {
    in_list(body, &|exit| {
        matches!(exit, Node::Continue { .. }).then(|| vec![step.clone(), exit.clone()])
    });
}

/// Does `node` hold an exit of the loop around it?
pub(in crate::eval) fn leaves(node: &Node) -> bool {
    match node {
        Node::Break { .. } | Node::Continue { .. } => true,
        _ => heads(node)
            .unwrap_or_else(|| node_children_ref(node))
            .into_iter()
            .any(leaves),
    }
}

/// The parts of a loop that are no part of its body.
fn heads(node: &Node) -> Option<Vec<&Node>> {
    Some(match node {
        #[cfg(feature = "std-surface")]
        Node::While { cond, .. } => vec![&**cond],
        Node::For { start, end, .. } => vec![&**start, &**end],
        Node::ForEach { collection, .. } => vec![&**collection],
        _ => return None,
    })
}

fn in_list(stmts: &mut Vec<Node>, to: &Rewrite) {
    for mut stmt in std::mem::take(stmts) {
        match to(&stmt) {
            Some(written) => stmts.extend(written),
            None => {
                in_node(&mut stmt, to);
                stmts.push(stmt);
            }
        }
    }
}

fn in_node(node: &mut Node, to: &Rewrite) {
    match node {
        Node::Block { stmts, .. } => in_list(stmts, to),
        #[cfg(feature = "std-surface")]
        Node::Region { body, .. } => in_list(body, to),
        Node::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            in_node(cond, to);
            in_list(then_branch, to);
            if let Some(branch) = else_branch {
                in_list(branch, to);
            }
        }
        Node::Match {
            scrutinee, arms, ..
        } => {
            in_node(scrutinee, to);
            for arm in arms {
                if let Some(guard) = &mut arm.guard {
                    in_node(guard, to);
                }
                // A bare `A => continue` becomes a block: its statements stand in a list there.
                match to(&arm.body) {
                    Some(stmts) => {
                        let span = arm.body.span();
                        arm.body = Node::Block { stmts, span };
                    }
                    None => in_node(&mut arm.body, to),
                }
            }
        }
        #[cfg(feature = "std-surface")]
        Node::While { cond, .. } => in_node(cond, to),
        Node::For { start, end, .. } => {
            in_node(start, to);
            in_node(end, to);
        }
        Node::ForEach { collection, .. } => in_node(collection, to),
        _ => {
            for child in node_children_mut(node) {
                in_node(child, to);
            }
        }
    }
}

fn number(value: i64, span: Span) -> Box<Node> {
    Box::new(Node::Lit(Literal::Int(value), span))
}

/// Write each exit in `cond`, the condition of a `while` that runs in the body of it now, as a
/// `break` of that `while` behind a note in `name`: which exit it is.
pub(super) fn note(cond: &mut Node, name: &str) {
    let noted = |exit: &Node| {
        let which = match exit {
            Node::Break { .. } => 1,
            Node::Continue { .. } => 2,
            _ => return None,
        };
        let span = exit.span();
        let note = Node::Assign {
            name: name.to_string(),
            value: number(which, span),
            span,
        };
        Some(vec![note, Node::Break { span }])
    };
    // A bare exit is no condition, so the condition itself is none.
    in_node(cond, &noted);
}

/// `inner`, a `while` with such a note in `name`, and behind it the exits of the loop around it.
pub(super) fn handed_on(inner: Node, name: &str) -> Node {
    let span = inner.span();
    let exits = [Node::Break { span }, Node::Continue { span }];
    let start = Node::Let {
        name: name.to_string(),
        mutable: true,
        ann: Some(TypeAnn::ScalarI64),
        value: number(0, span),
        span,
    };
    let mut stmts = vec![start, inner];
    for (which, exit) in (1..).zip(exits) {
        let read = Node::Lit(Literal::Ident(name.to_string()), span);
        stmts.push(Node::If {
            cond: Box::new(Node::Binary {
                op: BinOp::Eq,
                left: Box::new(read),
                right: number(which, span),
                span,
            }),
            then_branch: vec![exit],
            else_branch: None,
            span,
        });
    }
    Node::Block { stmts, span }
}
