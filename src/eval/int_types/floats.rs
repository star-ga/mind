// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The width of an `f32` operand, written out for both engines.
//!
//! A float constant beside an `f32` is an `f32`, as in `let a: f32 = 0.1`, so the build no
//! longer stops at `x * 2.0` or `x > 2.9`. The tree evaluator holds every float as an `f64`:
//! each result of `f32` arithmetic is rounded for it. Both act only on a number that the back
//! end holds as an `f32`: the value of an `if`, a `match` or an element can be held wider.

use super::ty::{Ty, above_i64, is_float};
use super::{Engine, Typer};
use crate::ast::{Literal, Node, TypeAnn};
use crate::opt::fold::const_int;

fn is_f32(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::ScalarF32) || matches!(ty, TypeAnn::Named(name) if name == "f32")
}

fn holds_f32(ty: &Ty) -> bool {
    matches!(ty, Ty::Is(ty) if is_f32(ty))
}

/// A float literal, also negated or in parentheses. A name or an expression of literals has
/// the type it is given elsewhere, and the mix with an `f32` stays refused.
fn is_constant(node: &Node) -> bool {
    match node {
        Node::Lit(Literal::Float(_), _) => true,
        Node::Neg { operand, .. } => is_constant(operand),
        Node::Paren(inner, _) => is_constant(inner),
        _ => false,
    }
}

/// A whole number that goes into a float place is written as that float, for both engines:
/// also where a group, a block, an `if` or a `match` gives it. `true` when one was written.
pub(super) fn whole_as_float(value: &mut Node) -> bool {
    let above = above_i64(value);
    match value {
        Node::Lit(literal, _) => {
            let Literal::Int(n) = *literal else {
                return false;
            };
            let number = if above { n as u64 as f64 } else { n as f64 };
            *literal = Literal::Float(number);
            true
        }
        // `-0` is the whole number 0, and `-0.0` is another float.
        Node::Neg { operand, span } if const_int(operand) == Some(0) => {
            let span = *span;
            *value = Node::Lit(Literal::Float(0.0), span);
            true
        }
        Node::Neg { operand, .. } => whole_as_float(operand),
        _ => {
            let ends = Typer::ends(value).into_iter();
            ends.fold(false, |written, end| whole_as_float(end) | written)
        }
    }
}

impl Typer<'_> {
    /// `value` goes into a variable, an argument, a field or a result of the type `place`.
    pub(super) fn float_place(&mut self, value: &mut Node, place: &TypeAnn) {
        if is_float(place) {
            self.note_inexact(value, is_f32(place));
            self.changed |= whole_as_float(value);
        }
    }

    /// Does the back end hold the number of `node` at the width of its type?
    pub(super) fn single(&self, node: &Node) -> bool {
        match node {
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(|b| b.single),
            Node::Neg { operand, .. } => self.single(operand),
            Node::Paren(inner, _) => self.single(inner),
            Node::Binary { left, right, .. } => self.single(left) || self.single(right),
            Node::Lit(Literal::Float(_), _) => true,
            Node::As { .. } | Node::Call { .. } | Node::FieldAccess { .. } => true,
            _ => false,
        }
    }

    /// A float constant beside an `f32` operand is an `f32`.
    pub(super) fn f32_beside(
        &mut self,
        (left, l): (&mut Node, &mut Ty),
        (right, r): (&mut Node, &mut Ty),
    ) {
        let (value, of, other) = if holds_f32(l) && self.single(left) && is_constant(right) {
            (right, r, l)
        } else if holds_f32(r) && self.single(right) && is_constant(left) {
            (left, l, r)
        } else {
            return;
        };
        self.cast(value, &TypeAnn::ScalarF32);
        *of = other.clone();
    }

    /// The evaluator rounds the result of `+ - * / %` over two `f32` operands.
    pub(super) fn f32_result(&mut self, node: &mut Node, l: &Ty, r: &Ty) {
        if self.engine == Engine::Evaluator && holds_f32(l) && holds_f32(r) && self.single(node) {
            self.cast(node, &TypeAnn::ScalarF32);
        }
    }

    /// The assignment of `value` to `name`, of the declared type `place`.
    pub(super) fn f32_taken(&mut self, name: &str, value: &mut Node, ty: &Ty, place: &TypeAnn) {
        let single = self.single(value);
        if !single {
            self.mark(name, |bound| bound.single = false);
        } else if self.engine == Engine::Evaluator && is_f32(place) && !holds_f32(ty) {
            self.cast(value, &TypeAnn::ScalarF32);
        }
    }
}
