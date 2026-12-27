// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The mark of an integer type that the back end keeps with a value, not with a name: where a
//! new value goes under a name, or a literal stands beside a typed operand, it is written.

use super::ty::{Int, Ty};
use super::{Bound, Engine, Typer};
use crate::ast::{Node, TypeAnn};
use crate::eval::declared_width::NarrowScalar;

impl Typer<'_> {
    /// `name = value`, where `target` is the binding of `name`.
    pub(super) fn keep_marks(&mut self, name: &str, target: &Bound, value: &mut Node) {
        // A `let` without a written type: the lowering has the mark on its first value only.
        if self.engine == Engine::Lowering
            && target.from.is_some()
            && target.ty.int() == Some(Int::U64)
            && !self.reads_unsigned(value)
        {
            self.cast(value, &TypeAnn::Named("u64".to_string()));
        }
        // The new value lives in 64 bits: arithmetic on the name no longer wraps by itself.
        if self.held_constant(value) {
            self.mark(name, |bound| bound.constant = true);
        }
        if self.may_be_half(value) {
            self.mark(name, |bound| bound.may_be_half = true);
        }
        if target.half && !self.is_half(value) {
            self.mark(name, |bound| bound.half = false);
        }
    }

    /// `a / -1` beside an unsigned `a` of 32 bits or less divides by the value of that type:
    /// `side`, a negative literal of no own type, is written in it.
    pub(super) fn unsigned_divisor(&mut self, side: &mut Node, own: &Ty, ty: &Ty) {
        let unsigned = matches!(
            ty.int(),
            Some(Int::Narrow(NarrowScalar::Unsigned(_)) | Int::Half(NarrowScalar::Unsigned(_)))
        );
        if let (true, Ty::Is(ann)) = (unsigned && *own == Ty::Lit, ty) {
            if self.is_negative(side) {
                self.cast(side, ann);
            }
        }
    }

    fn is_negative(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.is_negative(inner),
            Node::Neg { operand, .. } => self.number(operand).is_some_and(|n| n > 0),
            _ => self.number(node).is_some_and(|n| n < 0),
        }
    }
}
