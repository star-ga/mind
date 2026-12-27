// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number that the source fixes without writing it in the place is in the range of that place.
//!
//! The counter of a loop with two written bounds has known values, and so has a constant without a
//! written type. A literal in the place itself is judged by `wide::literal_range`. A calculation
//! wraps at the width of its type: `let m: u64 = 0 - 1;` is the largest `u64`.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::foreign::assigned;
use super::types::{Ty, above_i64, integer};
use super::wide::LITERAL_RANGE_CODE;
use super::{Stores, Want};
use crate::ast::{BinOp, Literal, Node, TypeAnn};
use crate::doc::render_type;
use crate::opt::fold::const_int;
use crate::type_checker::TYPE_ERR_CODE;

/// The place of an element, a key or a value of a collection.
pub(super) const PART: &str = "a part";

/// The least and the largest number of the integer type `ty`.
fn range(ty: &TypeAnn) -> Option<(i128, i128)> {
    let int = integer(ty)?;
    let top = 1i128 << (int.bits - u32::from(int.signed));
    Some((if int.signed { -top } else { 0 }, top - 1))
}

/// The value of a bound that the source writes.
fn number(bound: &Node) -> Option<i128> {
    let word = const_int(bound)?;
    Some(if above_i64(bound) {
        (word as u64).into()
    } else {
        word.into()
    })
}

impl Stores<'_> {
    /// Refuse the counter or the constant `node` at a place whose integer type does not hold its
    /// value; `true` when it was.
    pub(super) fn refuse_known(&mut self, node: &Node, want: Want) -> bool {
        let Some((low, high)) = range(want.ty) else {
            return false;
        };
        let (place, ty) = (want.place, render_type(want.ty));
        // A place of 64 bits and the other sign keeps the warning of its type, and so does a part of
        // a collection.
        let narrow = integer(want.ty).is_some_and(|int| int.bits < 64);
        let part = want.place == PART;
        if let Some((first, last)) = self.run_of(node).filter(|_| narrow && !part) {
            if first < low || last > high {
                let message = format!(
                    "this counter runs from {first} to {last}, and {place} of type `{ty}` holds \
                     {low} to {high}; write the cast `as {ty}` for the low bits"
                );
                self.report(message, node.span(), TYPE_ERR_CODE);
                return true;
            }
        }
        // A constant without a written type is judged by its value, where the place is narrower.
        if !narrow || self.constant_judged(node, want.ty) != Some(false) {
            return false;
        }
        let message = format!(
            "{place} of type `{ty}` cannot hold the value of this constant, the range is {low} to \
             {high}: write the cast `as {ty}` for the low bits"
        );
        self.report(message, node.span(), TYPE_ERR_CODE);
        true
    }

    /// Note the values of the counter `var`, which the next scope binds, where the source writes
    /// both bounds and no statement gives the name another value.
    pub(super) fn runs_over(&mut self, var: &str, (start, end): (&Node, &Node), body: &[Node]) {
        let bounds = number(start).zip(number(end));
        if let Some((first, end)) = bounds.filter(|(first, end)| first < end) {
            if !assigned(body).contains(var) {
                self.runs.push((self.names.len(), first, end - 1));
            }
        }
    }

    /// The first and the last value of the counter that `node` names.
    fn run_of(&self, node: &Node) -> Option<(i128, i128)> {
        let Node::Lit(Literal::Ident(name), _) = node else {
            return None;
        };
        let at = self.names.iter().rposition(|bound| bound.name == *name)?;
        let run = self.runs.iter().find(|run| run.0 == at)?;
        Some((run.1, run.2))
    }

    /// The operands of `/`, `%` or an order: a number below zero beside a `u64` is read as the large number
    /// with the same bits.
    pub(super) fn below_zero(&mut self, op: BinOp, sides: [(&Node, &Ty); 2]) {
        let adds = matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul);
        if adds || matches!(op, BinOp::Eq | BinOp::Ne) {
            return;
        }
        for at in 0..2 {
            let (Ty::Is(ty) | Ty::Free(ty)) = sides[1 - at].1 else {
                continue;
            };
            let unsigned = integer(ty).is_some_and(|int| !int.signed && int.bits == 64);
            let value = sides[at].0;
            let below = matches!(value, Node::Neg { .. } | Node::Paren(..)) && !above_i64(value);
            let Some(number) = const_int(value).filter(|n| below && unsigned && *n < 0) else {
                continue;
            };
            let ty = render_type(ty);
            let message = format!(
                "the number {number} is outside of the range of `{ty}`, the type of the value \
                 beside it; cast that value to a signed type, `(x as i64)`"
            );
            self.report(message, value.span(), LITERAL_RANGE_CODE);
        }
    }
}
