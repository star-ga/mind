// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the statements behind a binding do with its name. A use is sure only where it runs on
//! each way and the name still holds the value: behind a statement that may leave, and from a
//! statement that assigns the name on, nothing is sure. An inner binding of the same spelling
//! (a `let` of a block, a parameter, a pattern, a loop variable) is another name.

use super::{binds, may_leave, root};
use crate::ast::{Literal, Node, Param};
use crate::type_checker::nerve_walk;

/// What the statements after a binding do with its name.
#[derive(Clone, Default)]
pub(super) struct Uses {
    /// The greatest written index that is used on each way.
    pub(super) sure: Option<i64>,
    /// The greatest written index that is used on one way only.
    pub(super) some: Option<i64>,
    /// The name goes on, or has an index that is not written.
    pub(super) unseen: bool,
    /// Where the name stands alone on each way and so goes on.
    pub(super) passed: Vec<usize>,
    /// The value is that of a `let`, whose written type gives the longer length.
    pub(super) declared: bool,
}

/// Does a part of `node` assign `name`?
pub(super) fn assigns(node: &Node, name: &str) -> bool {
    let mut again = false;
    nerve_walk::walk(node, &mut |part| {
        again |= matches!(part, Node::Assign { name: of, .. } if of == name);
    });
    again
}

/// Does `node` make another name of this spelling for the statements behind it?
pub(super) fn makes(node: &Node, name: &str) -> bool {
    match node {
        Node::Let { name: of, .. } | Node::Const { name: of, .. } => of == name,
        Node::LetTuple { names, .. } => names.iter().any(|of| of == name),
        _ => false,
    }
}

impl Uses {
    /// The uses of `name` in the statements of one list.
    fn list(&mut self, nodes: &[Node], name: &str, mut certain: bool) {
        for node in nodes {
            certain &= !assigns(node, name);
            self.scan(node, name, certain);
            if makes(node, name) {
                return;
            }
            certain &= !may_leave(node);
        }
    }

    /// The body of a function or a closure: it may never run.
    fn body(&mut self, params: &[Param], body: &[Node], name: &str) {
        if !params.iter().any(|p| p.name == name) {
            self.list(body, name, false);
        }
    }

    /// The uses of `name` in `node`, which runs on each way when `certain`.
    pub(super) fn scan(&mut self, node: &Node, name: &str, certain: bool) {
        let is_it = |of: &Node| root(of) == Some(name) && matches!(of, Node::Lit(..));
        match node {
            Node::IndexAccess {
                receiver, index, ..
            } if is_it(receiver) => {
                self.scan(index, name, certain);
                self.index(index, certain);
            }
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } if is_it(receiver) => {
                self.scan(index, name, certain);
                self.scan(value, name, certain);
                self.index(index, certain);
            }
            Node::Lit(Literal::Ident(of), span) if of == name => {
                self.unseen = true;
                if certain {
                    self.passed.push(span.start());
                }
            }
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => {
                self.list(stmts, name, certain);
            }
            Node::FnDef(def, _) => self.body(&def.params, &def.body, name),
            Node::Closure(closure, _) => self.body(&closure.params, &closure.body, name),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.scan(cond, name, certain);
                self.list(then_branch, name, false);
                self.list(else_branch.as_deref().unwrap_or_default(), name, false);
            }
            Node::While { cond, body, .. } => {
                self.scan(cond, name, certain);
                self.list(body, name, false);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.scan(start, name, certain);
                self.scan(end, name, certain);
                if var != name {
                    self.list(body, name, false);
                }
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.scan(collection, name, certain);
                if var != name {
                    self.list(body, name, false);
                }
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.scan(scrutinee, name, certain);
                for arm in arms.iter().filter(|arm| !binds(&arm.pattern, name)) {
                    let guard = arm.guard.iter();
                    guard.for_each(|guard| self.scan(guard, name, false));
                    self.scan(&arm.body, name, false);
                }
            }
            Node::Logical { left, right, .. } => {
                self.scan(left, name, certain);
                self.scan(right, name, false);
            }
            _ => nerve_walk::for_each_child(node, &mut |child| self.scan(child, name, certain)),
        }
    }

    fn index(&mut self, index: &Node, certain: bool) {
        match index {
            Node::Paren(inner, _) => self.index(inner, certain),
            Node::Lit(Literal::Int(at), _) if certain => self.sure = self.sure.max(Some(*at)),
            Node::Lit(Literal::Int(at), _) => self.some = self.some.max(Some(*at)),
            _ => self.unseen = true,
        }
    }
}
