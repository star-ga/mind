// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A calculation on small integers that goes into 64 bits. The result has the width of its
//! operands, `u8 + u8` is a `u8`, so a number that needs more bits is cut before it gets there. A
//! warning says so: release 0.10.6 kept the whole number in some of these forms.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::Stores;
use super::types::{Ty, above_i64, integer};
use super::wide::LITERAL_RANGE_CODE;
use crate::ast::{BinOp, BitOp, Literal, Node, TypeAnn};
use crate::diagnostics::VALUE_CHANGE_CODE;
use crate::doc::render_type;
use crate::eval::int_types::starts_low;
use crate::opt::fold::const_int;

fn is_u64(ty: &Ty) -> bool {
    let (Ty::Is(ty) | Ty::Free(ty)) = ty else {
        return false;
    };
    integer(ty).is_some_and(|int| !int.signed && int.bits == 64)
}

/// Whether the result of `node` can need more bits than its operands have.
fn can_grow(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => can_grow(inner),
        Node::Binary {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul,
            ..
        }
        | Node::Bitwise { op: BitOp::Shl, .. }
        | Node::Neg { .. } => true,
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            can_grow(left) || can_grow(right)
        }
        _ => false,
    }
}

impl Stores<'_> {
    /// A loop counts in the type `ty` of one bound, and the other one is the literal `bound`: a
    /// number that the counter does not come to is refused. The end may be one behind the largest.
    pub(super) fn past_counter(&mut self, bound: &Node, ty: &TypeAnn) {
        let (Some(int), Some(n)) = (integer(ty), const_int(bound)) else {
            return;
        };
        let top = 1i128 << (int.bits - u32::from(int.signed));
        let low = if int.signed { -top } else { 0 };
        if int.bits == 64 || above_i64(bound) || (low..=top).contains(&n.into()) {
            return;
        }
        let ty = render_type(ty);
        let message = format!(
            "the bound {n} is no `{ty}`: a loop counts in the type of its bounds, and the largest \
             `{ty}` is {}; give the other bound a wider type, as in `(b as i64)`",
            top - 1
        );
        self.report(message, bound.span(), LITERAL_RANGE_CODE);
    }
}

/// Whether `node` holds a written number that the type `ty` does not: the calculation is an `i64`.
fn is_wide(node: &Node, ty: &TypeAnn) -> bool {
    match node {
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => is_wide(inner, ty),
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            is_wide(left, ty) || is_wide(right, ty)
        }
        Node::Lit(Literal::Int(n), _) => integer(ty).is_some_and(|int| {
            let top = 1i128 << (int.bits - u32::from(int.signed));
            int.bits == 32 && i128::from(*n) >= top
        }),
        _ => false,
    }
}

impl Stores<'_> {
    /// Whether `node` reads the counter of a loop, which has 64 bits with small bounds too, or a
    /// name that a closure captures and its record holds in 64 bits.
    pub(super) fn counts(&self, node: &Node) -> bool {
        match node {
            Node::Lit(Literal::Ident(name), _) => {
                let at = self.names.iter().rposition(|bound| bound.name == *name);
                at.is_some_and(|at| self.counters.contains(&at))
            }
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.counts(inner),
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let Node::Lit(Literal::Ident(name), _) = &**receiver else {
                    return false;
                };
                let record = name.strip_prefix("__clenv_self_");
                let record = record.map(|key| TypeAnn::Named(format!("__clenv_{key}")));
                record.is_some_and(|record| {
                    let declared = Ty::Is(super::canonical(&record)).field(field, self.fields);
                    matches!(declared, Ty::Is(TypeAnn::ScalarI64))
                })
            }
            Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                self.counts(left) || self.counts(right)
            }
            _ => false,
        }
    }

    /// The value of `node` when it is known here and the type `ty` holds it at each step.
    fn kept(&self, node: &Node, ty: &TypeAnn) -> Option<i128> {
        let value = match node {
            Node::Paren(inner, _) => self.kept(inner, ty)?,
            Node::Lit(..) => self.constant(node, 0)?.number(),
            Node::Neg { operand, .. } => -self.kept(operand, ty)?,
            Node::Binary {
                op, left, right, ..
            } => {
                let (a, b) = (self.kept(left, ty)?, self.kept(right, ty)?);
                match op {
                    BinOp::Add => a.checked_add(b)?,
                    BinOp::Sub => a.checked_sub(b)?,
                    BinOp::Mul => a.checked_mul(b)?,
                    BinOp::Div => a.checked_div(b)?,
                    BinOp::Mod => a.checked_rem(b)?,
                    _ => return None,
                }
            }
            _ => return None,
        };
        let int = integer(ty)?;
        let top = 1i128 << (int.bits - u32::from(int.signed));
        let low = if int.signed { -top } else { 0 };
        (low..top).contains(&value).then_some(value)
    }

    /// The body of a loop with the counter `var` from `start`. The type `ty` is the one of the
    /// bounds, for the places that take the counter; its value is an `i64` but for a `u64` range
    /// that starts high.
    pub(super) fn count(&mut self, var: &str, start: &Node, ty: Ty, body: &[Node]) {
        let marks = self.counters.len();
        if !is_u64(&ty) || starts_low(start) {
            self.counters.push(self.names.len());
        }
        self.scope(var, ty, body);
        self.counters.truncate(marks);
    }

    /// The type of `node` with what is known of its parts: a counter is the `i64` that it is, and
    /// a read of a list, a map or a text has the smaller type of its value.
    fn known(&mut self, node: &Node) -> Ty {
        match node {
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.known(inner),
            Node::Binary {
                op, left, right, ..
            } => {
                let (a, b) = (self.known(left), self.known(right));
                a.binary(op, b)
            }
            Node::Bitwise {
                op, left, right, ..
            } => {
                let (a, b) = (self.known(left), self.known(right));
                a.bitwise(op, b)
            }
            Node::Lit(Literal::Ident(_), _) if self.counts(node) => {
                let found = self.node(node, None);
                let signed = Ty::Is(TypeAnn::ScalarI64);
                if is_u64(&found) { signed } else { found }
            }
            Node::Call { span, .. } | Node::MethodCall { span, .. } => {
                let found = self.node(node, None);
                let read = self.small_reads.iter().find(|(at, _)| at == span);
                read.map_or(found, |(_, ty)| Ty::Is(ty.clone()))
            }
            _ => self.node(node, None),
        }
    }

    /// Whether the type `want` holds the calculation `node` by what is known of its parts.
    pub(super) fn fits_as_known(&mut self, node: &Node, want: &TypeAnn) -> bool {
        let reported = self.errs.len();
        let found = self.known(node);
        self.errs.truncate(reported);
        let (Ty::Is(ty) | Ty::Free(ty)) = &found else {
            return false;
        };
        let both = integer(want).zip(integer(ty));
        both.is_some_and(|(want, ty)| want.holds(ty))
    }

    pub(super) fn printed(&mut self, args: &[Node]) {
        for arg in args {
            let found = self.node(arg, None);
            self.wide_untyped(arg, &found, "`print` of a value", true);
            self.warn_small(arg, &found, &TypeAnn::ScalarI64);
        }
    }

    pub(super) fn small_operands(&mut self, sides: [(&Node, &Ty); 2]) {
        for at in 0..2 {
            if let Ty::Is(ty) | Ty::Free(ty) = sides[1 - at].1 {
                self.warn_small(sides[at].0, sides[at].1, ty);
            }
        }
    }

    /// Warn for the calculation `node` on integers of the type `found`, of less than 64 bits, that
    /// goes into a place of the type `want`, of 64 bits.
    pub(super) fn warn_small(&mut self, node: &Node, found: &Ty, want: &TypeAnn) {
        let (Ty::Is(ty) | Ty::Free(ty)) = found else {
            return;
        };
        let small = integer(ty).is_some_and(|int| int.bits < 64);
        let wide = integer(want).is_some_and(|int| int.bits == 64);
        if !small || !wide || !can_grow(node) || self.counts(node) || self.of_constants(node) {
            return;
        }
        if is_wide(node, ty) || self.kept(node, ty).is_some() {
            return;
        }
        let (ty, to) = (render_type(ty), render_type(want));
        let message = format!(
            "this calculation has the type `{ty}` of its operands: a result that needs more bits is \
             cut before it goes into an `{to}`; write the cast on an operand, `(a as {to}) + b`"
        );
        self.report(message, node.span(), VALUE_CHANGE_CODE);
    }
}
