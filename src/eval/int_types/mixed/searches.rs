// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a name that starts at -1 looks for: the least number or the greatest one.
//!
//! `if x >= m { continue; } m = x;` finds the least `x`, and there -1 is the largest `u64`.
//! `if x >= m { m = x; }` finds the greatest one, and there -1 is below each `x`. The comparison
//! is the same, so the way behind it decides: `m` gets its new value where `x` is below it, or
//! where it is above. `if m < 0 { m = x; }` takes the first number by itself: -1 is below 0.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::cmp::Ordering;
use std::collections::HashSet;

use super::first_sign::Ask;
use super::{is_order, mirrored, written};
use crate::ast::{BinOp, Literal, Node, Span};
use crate::type_checker::nerve_walk::{any, for_each_child};

/// The places of the names in the comparisons of one function that belong to a search.
#[derive(Default)]
pub(super) struct Searches {
    /// The name gets a new value where the other side is below it, and only there.
    least: HashSet<Span>,
    /// The other side is a written 0 or less, and the name gets a value where it is below that.
    first: HashSet<Span>,
}

/// What runs after a condition has one of its answers: the branch, and what stands behind the
/// `if` when only this way comes there.
struct Way<'n> {
    branch: &'n [Node],
    behind: &'n [Node],
}

impl Way<'_> {
    /// Does `name` get a value here? `target`: the name that gets the value of the `if`.
    fn gives(&self, name: &str, target: Option<&str>) -> bool {
        let assigns = |node: &Node| {
            any(
                node,
                &|n| matches!(n, Node::Assign { name: found, .. } if found == name),
            )
        };
        let another =
            |node: &Node| !matches!(node, Node::Lit(Literal::Ident(found), _) if found == name);
        self.branch.iter().chain(self.behind).any(assigns)
            || target == Some(name) && self.branch.last().is_some_and(another)
    }
}

impl Searches {
    /// The searches of `body`. Only one with a mark (`let m = -1`) is read.
    pub(super) fn of(body: &[Node]) -> Self {
        let mark = |node: &Node| {
            matches!(node, Node::Let { ann: None, value, .. }
                if written(value) == Some(Ordering::Less))
        };
        let mut found = Self::default();
        if body.iter().any(|node| any(node, &mark)) {
            found.list(body, None);
        }
        found
    }

    /// What the comparison with the name `side` looks for. `unsigned`: its other side is a `u64`.
    pub(super) fn asks(&self, side: &Node, unsigned: bool) -> Option<Ask> {
        match side {
            Node::Paren(inner, _) => self.asks(inner, unsigned),
            Node::Lit(_, at) if self.first.contains(at) => Some(Ask::First),
            Node::Lit(_, at) if unsigned && self.least.contains(at) => Some(Ask::Least),
            _ => None,
        }
    }

    /// `target`: the name that gets the value of the last statement.
    fn list(&mut self, statements: &[Node], target: Option<&str>) {
        for (at, statement) in statements.iter().enumerate() {
            let rest = &statements[at + 1..];
            self.node(statement, rest, target.filter(|_| rest.is_empty()));
        }
    }

    fn node(&mut self, node: &Node, rest: &[Node], target: Option<&str>) {
        match node {
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let other = else_branch.as_deref().unwrap_or_default();
                let way = |branch, over| Way {
                    branch,
                    behind: if ends(over) { rest } else { &[] },
                };
                let ways = [way(then_branch.as_slice(), other), way(other, then_branch)];
                self.condition(cond, false, &ways, target);
                self.list(then_branch, target);
                self.list(other, target);
            }
            Node::Assign { name, value, .. } => self.node(value, &[], Some(name)),
            Node::Paren(inner, _) => self.node(inner, &[], target),
            Node::Block { stmts: body, .. }
            | Node::Region { body, .. }
            | Node::While { body, .. }
            | Node::For { body, .. }
            | Node::ForEach { body, .. } => self.list(body, None),
            Node::FnDef(function, _) => self.list(&function.body, None),
            Node::Closure(closure, _) => self.list(&closure.body, None),
            _ => for_each_child(node, &mut |child| self.node(child, &[], None)),
        }
    }

    /// `ways`: what runs when `cond` is true, and what runs when it is false; the other way
    /// round inside of a `!`.
    fn condition(&mut self, cond: &Node, negated: bool, ways: &[Way; 2], target: Option<&str>) {
        match cond {
            Node::Paren(inner, _) => self.condition(inner, negated, ways, target),
            Node::Not { operand, .. } => self.condition(operand, !negated, ways, target),
            Node::Logical { left, right, .. } => {
                self.condition(left, negated, ways, target);
                self.condition(right, negated, ways, target);
            }
            Node::Binary {
                op, left, right, ..
            } if is_order(*op) => {
                for (side, other, seen) in [(left, right, *op), (right, left, mirrored(*op))] {
                    let Node::Lit(Literal::Ident(name), at) = bare(side) else {
                        continue;
                    };
                    let above = matches!(seen, BinOp::Gt | BinOp::Ge);
                    let first = matches!(written(other), Some(Ordering::Less | Ordering::Equal));
                    // The way with `other` below the name, or with the name below 0.
                    let below = usize::from((above != first) == negated);
                    let [here, there] = [below, 1 - below].map(|i| ways[i].gives(name, target));
                    if first && here {
                        self.first.insert(*at);
                    } else if here && !there {
                        self.least.insert(*at);
                    }
                }
            }
            _ => {}
        }
    }
}

fn bare(node: &Node) -> &Node {
    match node {
        Node::Paren(inner, _) => bare(inner),
        _ => node,
    }
}

/// Does no way come to the end of `statements`?
fn ends(statements: &[Node]) -> bool {
    match statements.last() {
        Some(Node::Return { .. } | Node::Break { .. } | Node::Continue { .. }) => true,
        Some(Node::Block { stmts: body, .. } | Node::Region { body, .. }) => ends(body),
        Some(Node::If {
            then_branch,
            else_branch: Some(other),
            ..
        }) => ends(then_branch) && ends(other),
        _ => false,
    }
}
