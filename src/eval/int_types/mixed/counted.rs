// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which values are made of a counter of a range. Such a value has the type of the bounds, and no program
//! wrote it: `let m = i;`, `[i, 5]`, `Some(i)`, and what is read out of them.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use crate::ast::{BinOp, Literal, Node};
use crate::eval::int_types::{Bound, Typer};

pub(super) fn is_arithmetic(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
    )
}

/// What an operand has to do with a counter.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::eval::int_types) enum Made {
    Without,
    OfCounter,
    /// Of a variable that starts with a counter and gets other values too.
    OfVariable,
}

impl Typer<'_> {
    /// Is the value of `node` made of a counter, and no cast gives it another type? Asked before the
    /// node is typed, for the pass writes casts of its own.
    pub(in crate::eval::int_types) fn counted(&self, node: &Node) -> bool {
        self.made_of(node, &|bound| bound.counter)
    }

    /// [`Self::counted`] of an operand, where the check asks (`unheld`).
    pub(in crate::eval::int_types) fn made(&self, node: &Node) -> Made {
        if !self.mixed.unheld.asked() || !self.counted(node) {
            return Made::Without;
        }
        match self.made_of(node, &|bound| bound.counter && bound.changes) {
            true => Made::OfVariable,
            false => Made::OfCounter,
        }
    }

    fn made_of(&self, node: &Node, asks: &dyn Fn(&Bound) -> bool) -> bool {
        let of = |node: &Node| self.made_of(node, asks);
        let last = |stmts: &[Node]| stmts.last().is_some_and(of);
        match node {
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(asks),
            Node::Paren(inner, _) | Node::Try { inner, .. } => of(inner),
            Node::Neg { operand, .. } | Node::BitNot { operand, .. } => of(operand),
            Node::Binary {
                op, left, right, ..
            } => is_arithmetic(*op) && (of(left) || of(right)),
            Node::Bitwise { left, .. } => of(left),
            Node::ArrayLit { elements, .. } | Node::Tuple { elements, .. } => {
                elements.iter().any(of)
            }
            Node::IndexAccess { receiver, .. } => of(receiver),
            // A part of a tuple; the field of a struct has a written type.
            Node::FieldAccess {
                receiver, field, ..
            } => field.parse::<usize>().is_ok() && of(receiver),
            Node::MethodCall {
                receiver, method, ..
            } => {
                let hands_on = ["unwrap", "expect", "get", "last", "pop", "clone"];
                hands_on.contains(&method.as_str()) && of(receiver)
            }
            Node::Call { callee, args, span } => {
                let sum = matches!(callee.as_str(), "Some" | "Ok" | "Err");
                let generic = || {
                    let found = self.decls.callee(callee, *span);
                    found.is_some_and(|found| !found.type_params.is_empty())
                };
                args.iter().any(of) && (sum || generic())
            }
            Node::Block { stmts, .. } => last(stmts),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => last(then_branch) || last(other),
            Node::Match { arms, .. } => arms.iter().any(|arm| of(&arm.body)),
            _ => false,
        }
    }

    /// The names that a pattern, a loop or a `let` bound since `mark` have parts of such a value.
    pub(in crate::eval::int_types) fn count_names(&mut self, counted: bool, mark: usize) {
        if counted {
            for name in self.order[mark..].to_vec() {
                self.mark(&name, |bound| bound.counter = true);
            }
        }
    }
}
