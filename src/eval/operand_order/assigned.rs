// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The outer variables that a piece of code assigns: one walk, in written order, with scopes.
//!
//! A `let` hides only what follows it in its own block: `{ s = 5; let s = 9; s }` assigns the
//! outer `s`. The operand order, the exit of a region and the loop-carried variables all read
//! this walk, so they agree on what an assignment reaches.

use crate::ast::{Literal, MatchArm, Node, Pattern, Span};
use crate::eval::closures::node_children_ref;

/// The assignments that count.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Of {
    /// `x = value`.
    Variable,
    /// `x = value`, and a store in an element: `x[i] = value`.
    VariableOrElement,
    /// `x = value`, for a local of the code too: the names that a loop may carry. A copy of an
    /// outer variable that has the name of a local changes no value.
    VariableOrLocal,
    /// What only an array takes: a store in an element, and `x = [a, b]`.
    Array,
}

/// The names from outside `code` that a statement list assigns, each one once.
pub(in crate::eval) fn in_list(code: &[Node], of: Of) -> Vec<String> {
    let mut walk = Walk::new(of);
    walk.list(code);
    walk.found
}

/// The names from outside `node` that evaluating it assigns, each one once.
pub(crate) fn in_node(node: &Node, of: Of) -> Vec<String> {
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

/// Does `node` give one value, and nothing else, when it is read two times in a row?
pub(in crate::eval) fn repeats(node: &Node) -> bool {
    !crate::type_checker::nerve_walk::any(node, &|node| {
        !matches!(
            node,
            Node::Lit(..)
                | Node::Paren(..)
                | Node::Neg { .. }
                | Node::Binary { .. }
                | Node::Bitwise { .. }
                | Node::As { .. }
                | Node::FieldAccess { .. }
                | Node::IndexAccess { .. }
        )
    })
}

/// May `args`, which run after `place` is read, change the value of it?
pub(in crate::eval) fn moved_by(place: &Node, args: &[Node]) -> bool {
    let Node::Lit(Literal::Ident(name), _) = place else {
        return !args.iter().all(repeats);
    };
    let assigns = |arg| in_node(arg, Of::Variable).contains(name);
    args.iter().any(assigns)
}

/// Is the call a statement that the pass for a written type may write as `place = call`? A `push`
/// changes its array in place: after an argument that replaces the array it must stay a call. An
/// `insert` and an `add` are written always, and `int_types` reads the call back out.
pub(in crate::eval) fn settled(call: &Node) -> bool {
    matches!(call, Node::MethodCall { receiver, method, args, .. }
        if method != "push" || repeats(receiver) && !moved_by(receiver, args))
}

/// One store `name[i] = value`.
pub(in crate::eval) struct Store<'a> {
    pub(in crate::eval) name: &'a str,
    pub(in crate::eval) span: Span,
    /// Does the code itself bind the array?
    pub(in crate::eval) local: bool,
}

/// The stores in an element that a statement list has, at every depth.
pub(in crate::eval) fn stores(code: &[Node]) -> Vec<Store<'_>> {
    let mut walk = Walk::new(Of::Variable);
    walk.list(code);
    walk.stores
}

struct Walk<'a> {
    of: Of,
    /// The names that the code itself binds, innermost last.
    locals: Vec<&'a str>,
    found: Vec<String>,
    stores: Vec<Store<'a>>,
}

impl<'a> Walk<'a> {
    fn new(of: Of) -> Self {
        Walk {
            of,
            locals: Vec::new(),
            found: Vec::new(),
            stores: Vec::new(),
        }
    }

    fn bind(&mut self, name: &'a str) {
        self.locals.push(name);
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
                self.bind(name);
            }
            Node::LetTuple { names, value, .. } => {
                self.node(value);
                names.iter().for_each(|name| self.bind(name));
            }
            Node::Assign { name, value, .. } => {
                self.node(value);
                let array =
                    || matches!(&**value, Node::ArrayLit { elements, .. } if !elements.is_empty());
                if self.of != Of::Array || array() {
                    self.assign(name);
                }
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
                if let Node::IndexAssign { receiver, span, .. } = node {
                    if let Node::Lit(Literal::Ident(name), _) = &**receiver {
                        let local = self.locals.contains(&name.as_str());
                        let span = *span;
                        self.stores.push(Store { name, span, local });
                        if matches!(self.of, Of::VariableOrElement | Of::Array) {
                            self.assign(name);
                        }
                    }
                }
            }
        }
    }

    fn loop_body(&mut self, var: &'a str, body: &'a [Node]) {
        self.scope(|walk| {
            walk.bind(var);
            walk.list(body);
        });
    }

    fn pattern(&mut self, pattern: &'a Pattern) {
        match pattern {
            Pattern::Ident(name) => self.bind(name),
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
