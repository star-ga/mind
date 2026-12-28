// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The counter of a loop is an `i64`, whatever type its bounds have, and so is what a program makes of it
//! without a written type: `let m = if c { i } else { 0 };`, `(i, 1)`, `Some(i)`, `[i]`. This pass knows such
//! a name by the type of the bounds, for a place of that type takes it. A number beside it, or in its place,
//! is judged by the 64 bits that it has. The same holds for `a & b` of 8 or 16 bits: it asks for no width, like
//! a literal, until release 0.11.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::types::{self, Ty, integer};
use super::{Stores, canonical};
use crate::ast::{BitOp, Literal, Node, Pattern, TypeAnn};
use crate::eval::int_types::starts_low;
use crate::type_checker::nerve_walk::any;

/// An `i64` that no program wrote.
fn word() -> Ty {
    Ty::Is(canonical(&TypeAnn::ScalarI64)).free()
}

fn is_small(ty: &Ty) -> bool {
    matches!(ty, Ty::Is(ty) | Ty::Free(ty) if integer(ty).is_some_and(|int| int.bits < 64))
}

/// Is `ty` an integer of 8 or 16 bits, or a value with such a part?
fn has_narrow(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::Tuple { elements: parts } | TypeAnn::Generic { args: parts, .. } => {
            parts.iter().any(has_narrow)
        }
        TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => has_narrow(element),
        ty => integer(ty).is_some_and(|int| int.bits < 32),
    }
}

fn joins(op: &BitOp) -> bool {
    !matches!(op, BitOp::Shl | BitOp::Shr)
}

impl Stores<'_> {
    /// The type of `node` with each counter as the `i64` that it is, and each result of `&`, `|` or `^`
    /// without a width, when it is another one than `found`.
    pub(super) fn whole(&mut self, node: &Node, found: &Ty) -> Option<Ty> {
        let names = self.names.iter().any(|bound| bound.whole.is_some());
        let bits = matches!(found, Ty::Is(ty) | Ty::Free(ty) if has_narrow(ty));
        // Inside of such a walk each name has that type already.
        if self.counted || !names && !bits {
            return None;
        }
        let reads = |node: &Node| match node {
            Node::Lit(Literal::Ident(name), _) => {
                self.bound(name).is_some_and(|bound| bound.whole.is_some())
            }
            Node::Bitwise { op, .. } => bits && joins(op),
            _ => false,
        };
        if !any(node, &reads) {
            return None;
        }
        let (reported, mixed, widened) = (self.errs.len(), self.mixed, self.widened);
        self.counted = true;
        let whole = self.node(node, None);
        self.counted = false;
        self.errs.truncate(reported);
        (self.mixed, self.widened) = (mixed, widened);
        (whole != *found).then_some(whole)
    }

    /// The type `ty` of a calculation with `op`: such a walk reads a small result of `&`, `|` or `^` as
    /// a literal.
    pub(super) fn open_bits(&self, op: &BitOp, ty: Ty) -> Ty {
        let small = matches!(&ty, Ty::Is(ty) | Ty::Free(ty) if has_narrow(ty));
        match self.counted && small && joins(op) {
            true => Ty::Int,
            false => ty,
        }
    }

    /// The types of two operands, and what a number beside them is judged by.
    pub(super) fn both_sides(&mut self, left: &Node, right: &Node) -> ((Ty, Ty), [Ty; 2]) {
        let (a, b) = (self.node(left, None), self.node(right, None));
        let whole = [(left, &a), (right, &b)]
            .map(|(side, own)| self.whole(side, own).unwrap_or_else(|| own.clone()));
        ((a, b), whole)
    }

    /// The name `name` that was bound last has 64 bits, as `whole` says.
    pub(super) fn mark_whole(&mut self, name: &str, whole: Option<Ty>) {
        let bound = self.names.iter_mut().rev().find(|bound| bound.name == name);
        if let (Some(bound), Some(whole)) = (bound, whole) {
            bound.whole = (bound.ty != whole).then_some(whole);
        }
    }

    /// The names of `pattern`, which matches a value of the type `whole`, and its numbers.
    pub(super) fn whole_pattern(&mut self, pattern: &Pattern, whole: &Ty) -> Vec<(i64, Ty)> {
        let (mut names, mut numbers) = (Vec::new(), Vec::new());
        types::pattern(pattern, whole.clone(), &mut |leaf, ty| match leaf {
            Pattern::Ident(name) => names.push((name.clone(), ty)),
            Pattern::Literal(Literal::Int(word)) => numbers.push((*word, ty)),
            _ => {}
        });
        for (name, ty) in names {
            self.mark_whole(&name, Some(ty));
        }
        numbers
    }

    /// The body of a loop with the counter `var` from `start`. The type `ty` is the one of the
    /// bounds, for the places that take the counter; its value is an `i64` but for a `u64` range
    /// that starts high.
    pub(super) fn count(&mut self, var: &str, start: &Node, ty: Ty, body: &[Node]) {
        let (marks, mark) = (self.counters.len(), self.names.len());
        if ty != Ty::u64() || starts_low(start) {
            self.counters.push(mark);
        }
        let whole = is_small(&ty).then(word);
        self.bind(var, ty, false);
        self.mark_whole(var, whole);
        self.stmts(body, None);
        self.names.truncate(mark);
        self.counters.truncate(marks);
    }
}
