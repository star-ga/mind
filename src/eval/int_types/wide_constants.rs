// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A constant of 64 bits beside a 32-bit value.
//!
//! The build takes a constant beside a 32-bit value for a number that is written there, which has
//! the type of that value, and cuts it to 32 bits. The name of a constant and a number that 32 bits
//! do not hold have a type of their own: there the 32-bit value goes to 64 bits first, as it does
//! beside every other `i64`.

use super::ty::{Int, Ty};
use super::{Engine, Typer};
use crate::ast::{Literal, Node, TypeAnn};

impl Typer<'_> {
    /// May the build hold the value of `node` as a constant?
    pub(super) fn held_constant(&self, node: &Node) -> bool {
        let named = |node: &Node| match node {
            Node::Lit(Literal::Ident(name), _) => self.bound(name).map(|bound| bound.constant),
            _ => Some(false),
        };
        match node {
            Node::Lit(Literal::Int(_), _) | Node::Block { .. } => true,
            Node::Lit(Literal::Ident(_), _) => named(node).unwrap_or(true),
            // A constant of a module: `m.K`.
            Node::FieldAccess { receiver, .. } => named(receiver).is_none(),
            Node::Paren(inner, _)
            | Node::Neg { operand: inner, .. }
            | Node::As { expr: inner, .. } => self.held_constant(inner),
            _ => false,
        }
    }

    /// The two operands of a calculation or a comparison.
    pub(super) fn wide_beside(&mut self, left: (&mut Node, &Ty), right: (&mut Node, &Ty)) {
        if self.engine != Engine::Lowering {
            return;
        }
        let half = |ty: &Ty| matches!(ty.int(), Some(Int::Half(_)));
        let (value, other) = match (half(left.1), half(right.1)) {
            (true, false) => (left, right),
            (false, true) => (right, left),
            // A constant of 32 bits with the other sign: 64 bits hold both numbers.
            (true, true) if left.1.int() != right.1.int() => {
                if self.held_constant(right.0) && self.may_be_half(left.0) {
                    self.cast(left.0, &TypeAnn::ScalarI64);
                } else if self.held_constant(left.0) && self.may_be_half(right.0) {
                    self.cast(right.0, &TypeAnn::ScalarI64);
                }
                return;
            }
            _ => return,
        };
        let wide = other.1.int() == Some(Int::Wide) && self.held_constant(other.0);
        if wide && self.may_be_half(value.0) {
            self.cast(value.0, &TypeAnn::ScalarI64);
        }
    }
}
