// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The changes of the strict rule that need no order of the program: a field or an element, a
//! value without a name, and a result that nobody takes.

use std::collections::{BTreeMap, BTreeSet};

use super::super::nerve_walk;
use super::super::parts::path;
use super::{Changing, Lent, bare};
use crate::ast::{Literal, Module, Node};
use crate::eval::int_types::changes_first;

/// The calls that change an argument, read without the order of the program.
pub(super) struct Calls<'a> {
    pub(super) own: &'a BTreeSet<String>,
    pub(super) table: &'a Changing,
    pub(super) lent: Lent,
    pub(super) text: &'a str,
}

type Found = BTreeMap<(usize, usize), String>;

impl Calls<'_> {
    /// The argument that the call `node` changes.
    fn argument<'n>(&self, node: &'n Node) -> Option<&'n Node> {
        let Node::Call { callee, args, .. } = bare(node) else {
            return None;
        };
        let std = || (!self.own.contains(callee) && changes_first(callee)).then_some(0);
        args.get(self.table.argument(callee).or_else(std)?)
    }

    /// The source text of `node` without its blanks, or `None` when a call stands in it.
    fn place(&self, node: &Node) -> Option<String> {
        let mut calls = false;
        nerve_walk::walk(node, &mut |part| {
            calls |= matches!(part, Node::Call { .. } | Node::MethodCall { .. });
        });
        let span = node.span();
        let text = self.text.get(span.start()..span.end())?;
        let place = text.chars().filter(|c| !c.is_whitespace()).collect();
        (!calls).then_some(place)
    }

    /// Find each change of a field or an element whose result does not go back into that place, and
    /// each change of a value that no name holds and that is not new. The result: is any changed?
    pub(super) fn places(&self, module: &Module, found: &mut Found) -> bool {
        let mut back = BTreeSet::new();
        let mut deep = false;
        for item in &module.items {
            nerve_walk::walk(item, &mut |node| {
                let (place, value) = match node {
                    Node::FieldAssign {
                        receiver,
                        field,
                        value,
                        ..
                    } => (
                        self.place(receiver).map(|of| format!("{of}.{field}")),
                        value,
                    ),
                    Node::IndexAssign {
                        receiver,
                        index,
                        value,
                        ..
                    } => {
                        let parts = self.place(receiver).zip(self.place(index));
                        (parts.map(|(of, at)| format!("{of}[{at}]")), value)
                    }
                    _ => return,
                };
                let mut change: &Node = value;
                while let Some(argument) = self.argument(change) {
                    if place.is_some() && self.place(bare(argument)) == place {
                        back.insert(change.span().start());
                    }
                    change = argument;
                }
            });
        }
        for item in &module.items {
            nerve_walk::walk(item, &mut |node| {
                let (Node::Call { span, .. }, Some(argument)) = (node, self.argument(node)) else {
                    return;
                };
                if path(argument).is_some_and(|path| !path.contains('.')) || self.is_new(argument) {
                    return;
                }
                deep = true;
                if !back.contains(&span.start()) {
                    found.insert((span.start(), span.end()), String::new());
                }
            });
        }
        deep
    }

    /// Is `value` one that no place holds yet?
    fn is_new(&self, value: &Node) -> bool {
        match bare(value) {
            // The change of an argument is judged at its own call.
            Node::Call { callee, args, .. } => {
                let mut given = self.lent.get(callee).into_iter().flatten();
                self.argument(value).is_some()
                    || given.all(|at| args.get(*at).is_none_or(|arg| self.is_new(arg)))
            }
            Node::Lit(literal, _) => !matches!(literal, Literal::Ident(_)),
            Node::StructLit { .. } => true,
            _ => false,
        }
    }

    /// Find each change whose result nobody takes. `taken`: the value of `node` is read.
    pub(super) fn dropped(&self, node: &Node, taken: bool, found: &mut Found) {
        let mut list = |body: &[Node], taken: bool| {
            for (at, stmt) in body.iter().enumerate() {
                self.dropped(stmt, taken && at + 1 == body.len(), found);
            }
        };
        match node {
            Node::FnDef(fd, _) => list(&fd.body, fd.ret_type.is_some()),
            Node::Block { stmts, .. } => list(stmts, taken),
            Node::Region { body, .. } => list(body, taken),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                list(then_branch, taken);
                list(else_branch.as_deref().unwrap_or_default(), taken);
                self.dropped(cond, true, found);
            }
            Node::While { body, .. } | Node::For { body, .. } | Node::ForEach { body, .. } => {
                list(body, false);
            }
            Node::Match { arms, .. } => {
                let bodies = arms.iter().map(|arm| &arm.body);
                bodies.for_each(|body| self.dropped(body, taken, found));
            }
            _ => {
                if !taken && self.argument(node).is_some() {
                    let span = node.span();
                    found.insert((span.start(), span.end()), String::new());
                }
                nerve_walk::for_each_child(node, &mut |child| self.dropped(child, true, found));
            }
        }
    }
}
