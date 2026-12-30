// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The width of an `f32` operand, written out for both engines.
//!
//! A float constant beside an `f32` is an `f32`, as in `let a: f32 = 0.1`, so the build no
//! longer stops at `x * 2.0` or `x > 2.9`. The tree evaluator holds every float as an `f64`:
//! each result of `f32` arithmetic is rounded for it. Both act only on a number that the back
//! end holds as an `f32`: the value of a `match` or an element of a list can be held wider.
//!
//! A value that goes into an `f32` is rounded there ([`Typer::rounded`]): its type decides, and
//! not the form of the expression.

pub(super) mod single;

use super::ty::{Ty, above_i64, is_float};
use super::{Engine, Typer};
use crate::ast::{Literal, Node, TypeAnn};
use crate::opt::fold::const_int;

pub(super) mod held;

pub(super) fn is_f32(ty: &TypeAnn) -> bool {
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
            self.held_place(value);
            self.note_inexact(value, is_f32(place));
            if is_f32(place) {
                self.round_once(value);
            }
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
            Node::If {
                then_branch,
                else_branch: Some(branch),
                ..
            } => [then_branch, branch].iter().all(|b| self.single_block(b)),
            Node::Block { stmts, .. } => self.single_block(stmts),
            // A part of a fixed array has the type of the array.
            Node::IndexAccess { receiver, .. } => match &**receiver {
                Node::Lit(Literal::Ident(name), _) => self
                    .bound(name)
                    .is_some_and(|b| matches!(b.ty, Ty::Is(TypeAnn::Array { .. }))),
                _ => false,
            },
            _ => false,
        }
    }

    /// [`Self::single`] for the value of a block; one with names of its own is not known here.
    fn single_block(&self, stmts: &[Node]) -> bool {
        matches!(stmts, [value] if self.single(value))
    }

    /// `value`, of the type `ty`, goes into a place of the type `place`: into an `f32` it goes as
    /// the nearest `f32`. A value of a type that is not known here stays: the build rounds a
    /// number of 64 bits there or stops.
    pub(super) fn rounded(&mut self, value: &mut Node, ty: &Ty, place: &TypeAnn) {
        let wide = match ty {
            // Its parts can be wider than the type that they give together.
            Ty::Is(ty) if is_f32(ty) => !Self::ends(value).is_empty() && !self.single(value),
            Ty::Is(ty) => is_float(ty),
            _ => false,
        };
        if !is_f32(place) {
            // The build holds an `f32` in 32 bits, and a place of an `f64` has 64.
            if holds_f32(ty) && is_float(place) && self.engine == Engine::Lowering {
                self.cast(value, &TypeAnn::ScalarF64);
            }
            return;
        }
        if wide {
            return self.cast(value, &TypeAnn::ScalarF32);
        }
        // One path gives an `f32` and another one a constant.
        let ends = Self::ends(value).into_iter();
        for end in ends.filter(|end| is_constant(end)) {
            self.cast(end, &TypeAnn::ScalarF32);
        }
    }

    /// The last statement of a function, whose value is the result. The back end rounds the value
    /// of a `return` itself.
    pub(super) fn last_value(&mut self, body: &mut [Node], ty: &Ty) {
        let Some(last) = body.last_mut() else {
            return;
        };
        self.store_result(last, ty);
        if let (false, Some(place)) = (matches!(last, Node::Return { .. }), self.result.clone()) {
            self.rounded(last, ty, &place);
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
        self.round_once(value);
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
        self.rounded(value, ty, place);
        if !self.single(value) {
            self.mark(name, |bound| bound.single = false);
        }
    }
}
