// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A literal with a computed element is a record. A read of it takes the width and the sign of an
//! element from the written type alone, so a `let` without one gets it written here. So does a name
//! for a row of narrow or unsigned 64-bit elements, and the name of the only arm of a `match` on a list
//! that the lowering cannot trace: `match m.get(1) { b => b[0] }` runs as a `let` of `b`.

use super::ty::{HOLE, Int, Ty, element};
use super::{Engine, Typer, above_i64};
use crate::ast::{Literal, MatchArm, Node, Pattern, TypeAnn};
use crate::eval::declared_width::apply_narrow_kind;

impl Typer<'_> {
    /// Does the lowering read an element of the list `value`, a `let` without a written type, as
    /// an `i64`? A literal with a number above `i64::MAX` is a list of `u64`, and no text says so
    /// at the read: the pass writes the type there.
    pub(super) fn unread_list(&self, value: &Node) -> bool {
        let tail = |stmts: &[Node]| stmts.last().is_some_and(|last| self.unread_list(last));
        match value {
            Node::Paren(inner, _) => self.unread_list(inner),
            Node::ArrayLit { elements, .. } => elements
                .iter()
                .any(|e| above_i64(e) || matches!(e, Node::ArrayLit { .. }) && self.unread_list(e)),
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(|b| !b.seen),
            Node::Block { stmts, .. } => tail(stmts),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => tail(then_branch) || else_branch.as_deref().is_some_and(tail),
            Node::Match { arms, .. } => arms.iter().any(|arm| self.unread_list(&arm.body)),
            _ => false,
        }
    }

    /// Does `let x = value`, whose type is `ty`, need that type written? Each element has the
    /// integer type of the literal, or is a written number that the type holds: with a signed
    /// value beside an unsigned one no one type reads both.
    pub(super) fn writes_elements(&mut self, value: &Node, ty: &Ty) -> bool {
        let elements = match value {
            Node::ArrayLit { elements, .. } => elements,
            Node::IndexAccess { .. } => {
                let list = matches!(ty, Ty::Is(TypeAnn::Generic { name, .. }) if name == "array");
                let int = element(ty.clone()).int();
                let read = matches!(int, Some(Int::U64 | Int::Narrow(_)));
                return self.engine == Engine::Lowering && list && read;
            }
            _ => return false,
        };
        let computed = |e: &Node| crate::opt::fold::const_int(e).is_none();
        if self.engine != Engine::Lowering || !elements.iter().any(computed) {
            return false;
        }
        let int = element(ty.clone()).int();
        let width = match int {
            Some(Int::U64) => None,
            Some(Int::Narrow(kind)) => Some(kind),
            _ => return false,
        };
        let written = |e: &Node| crate::opt::fold::const_int(e).or_else(|| self.number(e));
        let numbers: Vec<Option<i64>> = elements.iter().map(written).collect();
        elements
            .iter()
            .zip(numbers)
            .all(|(e, number)| match number {
                // A number over the largest `i64` is a `u64` by itself; it is no negative one.
                _ if above_i64(e) => width.is_none(),
                Some(n) => width.map_or(n >= 0, |kind| apply_narrow_kind(n, kind) == n),
                // A shift or a bit operation of numbers has no type of its own: a `u64` holds it.
                None => {
                    let of = self.expr(&mut e.clone());
                    let open = of == Ty::Lit && !matches!(e, Node::Neg { .. });
                    of.int() == int || open && width.is_none()
                }
            })
    }

    /// The type `of` of `value` where it is a list and `value` is a form that the lowering does not
    /// trace, for the name of an arm that takes each value.
    pub(super) fn arm_list(&self, value: &Node, arms: &[MatchArm], of: &Ty) -> Option<TypeAnn> {
        let named = arms
            .first()
            .is_some_and(|arm| arm.guard.is_none() && matches!(arm.pattern, Pattern::Ident(_)));
        let traced = match value {
            Node::Paren(inner, _) => return self.arm_list(inner, arms, of),
            Node::Block { stmts, .. } => stmts.len() == 1,
            Node::MethodCall { .. } | Node::Region { .. } => false,
            // The word of a map read is written with its type: `m.get(1) as array<i64>`.
            Node::Match { .. } | Node::Try { .. } | Node::As { .. } => false,
            _ => true,
        };
        if !named || traced || self.engine != Engine::Lowering {
            return None;
        }
        let Ty::Is(ty) = of.clone().or_i64() else {
            return None;
        };
        let list = matches!(&ty, TypeAnn::Generic { name, .. } if name == "array");
        (list && !open(&ty)).then_some(ty)
    }
}

/// Is a part of `ty` not known?
fn open(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::Named(name) => name == HOLE,
        TypeAnn::Generic { args: parts, .. } | TypeAnn::Tuple { elements: parts } => {
            parts.iter().any(open)
        }
        _ => false,
    }
}

/// `match value { name => body }` as `{ let name: list = value; body }`.
pub(super) fn arm_as_let(node: &mut Node, list: TypeAnn) {
    let Node::Match {
        scrutinee,
        arms,
        span,
    } = node
    else {
        return;
    };
    let span = *span;
    let nothing = || Node::Lit(Literal::Int(0), span);
    let value = Box::new(std::mem::replace(&mut **scrutinee, nothing()));
    let arm = arms.swap_remove(0);
    let Pattern::Ident(name) = arm.pattern else {
        return;
    };
    let bind = Node::Let {
        name,
        mutable: true,
        ann: Some(list),
        value,
        span: arm.span,
    };
    let mut stmts = vec![bind];
    match arm.body {
        Node::Block { stmts: own, .. } => stmts.extend(own),
        own => stmts.push(own),
    }
    *node = Node::Block { stmts, span };
}
