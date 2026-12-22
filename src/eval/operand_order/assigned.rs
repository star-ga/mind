// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The outer variables that a piece of code assigns: one walk, in written order, with scopes.
//!
//! A `let` hides only what follows it in its own block: `{ s = 5; let s = 9; s }` assigns the
//! outer `s`. The operand order, the exit of a region and the loop-carried variables all read
//! this walk, so they agree on what an assignment reaches.

use crate::ast::{Literal, MatchArm, Node, Pattern};
use crate::eval::closures::node_children_ref;

/// The assignments that count.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::eval) enum Of {
    /// `x = value`.
    Variable,
    /// `x = value`, and a store in an element: `x[i] = value`.
    VariableOrElement,
    /// `x = value`, for a local of the code too: the names that a loop may carry. A copy of an
    /// outer variable that has the name of a local changes no value.
    VariableOrLocal,
}

/// The names from outside `code` that a statement list assigns, each one once.
pub(in crate::eval) fn in_list(code: &[Node], of: Of) -> Vec<String> {
    let mut walk = Walk::new(of);
    walk.list(code);
    walk.found
}

/// The names from outside `node` that evaluating it assigns, each one once.
pub(in crate::eval) fn in_node(node: &Node, of: Of) -> Vec<String> {
    let mut walk = Walk::new(of);
    walk.node(node);
    walk.found
}

/// The names from outside `arm` that its guard assigns: a name of the pattern is not one.
pub(in crate::eval) fn in_guard(arm: &MatchArm, of: Of) -> Vec<String> {
    let mut walk = Walk::new(of);
    walk.pattern(&arm.pattern);
    arm.guard.iter().for_each(|guard| walk.node(guard));
    walk.found
}

struct Walk<'a> {
    of: Of,
    /// The names that the code itself binds, innermost last.
    locals: Vec<&'a str>,
    found: Vec<String>,
}

impl<'a> Walk<'a> {
    fn new(of: Of) -> Self {
        Walk {
            of,
            locals: Vec::new(),
            found: Vec::new(),
        }
    }

    fn assign(&mut self, name: &str) {
        let counts = self.of == Of::VariableOrLocal || !self.locals.contains(&name);
        if counts && !self.found.iter().any(|known| known == name) {
            self.found.push(name.to_string());
        }
    }

    /// Statements of one scope: its bindings end with it.
    fn list(&mut self, stmts: &'a [Node]) {
        self.scope(|walk| stmts.iter().for_each(|stmt| walk.node(stmt)));
    }

    fn scope(&mut self, code: impl FnOnce(&mut Self)) {
        let mark = self.locals.len();
        code(self);
        self.locals.truncate(mark);
    }

    fn node(&mut self, node: &'a Node) {
        match node {
            Node::Let { name, value, .. } => {
                self.node(value);
                self.locals.push(name);
            }
            Node::LetTuple { names, value, .. } => {
                self.node(value);
                self.locals.extend(names.iter().map(String::as_str));
            }
            Node::Assign { name, value, .. } => {
                self.node(value);
                self.assign(name);
            }
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.list(stmts),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond);
                self.list(then_branch);
                self.list(else_branch.as_deref().unwrap_or_default());
            }
            Node::While { cond, body, .. } => {
                self.node(cond);
                self.list(body);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.node(start);
                self.node(end);
                self.loop_body(var, body);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.node(collection);
                self.loop_body(var, body);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee);
                for arm in arms {
                    self.scope(|walk| {
                        walk.pattern(&arm.pattern);
                        arm.guard.iter().for_each(|guard| walk.node(guard));
                        walk.node(&arm.body);
                    });
                }
            }
            _ => {
                node_children_ref(node)
                    .into_iter()
                    .for_each(|n| self.node(n));
                if let (Node::IndexAssign { receiver, .. }, Of::VariableOrElement) = (node, self.of)
                    && let Node::Lit(Literal::Ident(name), _) = &**receiver
                {
                    self.assign(name);
                }
            }
        }
    }

    fn loop_body(&mut self, var: &'a str, body: &'a [Node]) {
        self.scope(|walk| {
            walk.locals.push(var);
            walk.list(body);
        });
    }

    fn pattern(&mut self, pattern: &'a Pattern) {
        match pattern {
            Pattern::Ident(name) => self.locals.push(name),
            Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                parts.iter().for_each(|part| self.pattern(part));
            }
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, part)| self.pattern(part));
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }
}
