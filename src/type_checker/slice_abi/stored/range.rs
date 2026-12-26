// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2408: a number that the source writes is a value of the type of its place.
//!
//! `let a: i8 = -200;` kept the low 8 bits, 56. A decimal literal, with a `-` or without, takes the
//! type of its place, and a place of an integer type refuses one outside of the range of that type.
//! A literal that writes its bits (`0xFF`) keeps them, and a cast says that the low bits are meant.
//! A calculation wraps at the width of its type: `let m: u64 = 0 - 1;` is the largest `u64`.
//! Beside a value of an unsigned type a number below zero is refused where the operator reads it as
//! the large number with the same bits: `/`, `%` and the four orders.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::foreign::assigned;
use super::types::{Ty, above_i64, integer};
use super::wide::LITERAL_RANGE_CODE;
use super::{Stores, Want};
use crate::ast::{BinOp, Literal, Node, TypeAnn};
use crate::doc::render_type;
use crate::type_checker::TYPE_ERR_CODE;

/// The least and the largest number of the integer type `ty`.
fn range(ty: &TypeAnn) -> Option<(i128, i128)> {
    let int = integer(ty)?;
    let top = 1i128 << (int.bits - u32::from(int.signed));
    Some((if int.signed { -top } else { 0 }, top - 1))
}

impl Stores<'_> {
    /// The value of `node`, when it is a decimal literal, with a `-` or without.
    fn written_number(&self, node: &Node) -> Option<i128> {
        match node {
            Node::Paren(inner, _) => self.written_number(inner),
            Node::Lit(Literal::Int(n), span) => {
                let text = self.text_at(*span);
                let decimal = text.starts_with(|c: char| c.is_ascii_digit())
                    && !text.starts_with("0x")
                    && !text.starts_with("0X")
                    && !text.starts_with("0b")
                    && !text.starts_with("0B")
                    && !text.starts_with("0o")
                    && !text.starts_with("0O");
                let value = match above_i64(node) {
                    true => i128::from(*n as u64),
                    false => i128::from(*n),
                };
                decimal.then_some(value)
            }
            Node::Neg { operand, .. } => self.written_number(operand).map(|n| -n),
            _ => None,
        }
    }

    /// Refuse `node` at a place whose integer type has no such number; `true` when it was.
    pub(super) fn refuse_range(&mut self, node: &Node, want: Want) -> bool {
        let Some((low, high)) = range(want.ty) else {
            return false;
        };
        let (place, ty) = (want.place, render_type(want.ty));
        if let Some(number) = self.written_number(node) {
            if (low..=high).contains(&number) {
                return false;
            }
            let message = format!(
                "the number {number} is outside of the range of `{ty}`, {low} to {high}, and \
                 {place} has that type; write a number of the range, or `({number}) as {ty}` for \
                 the low bits"
            );
            self.report(message, node.span(), LITERAL_RANGE_CODE);
            return true;
        }
        if let Some((first, last)) = self.run_of(node) {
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
        let narrow = integer(want.ty).is_some_and(|int| int.bits < 64);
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
        let bounds = self.written_number(start).zip(self.written_number(end));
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

    /// The operands of `op`: a number below zero beside a value of an unsigned type.
    pub(super) fn below_zero(&mut self, op: BinOp, sides: [(&Node, &Ty); 2]) {
        let reads_all = matches!(
            op,
            BinOp::Div | BinOp::Mod | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        );
        for at in 0..2 {
            let (Ty::Is(ty) | Ty::Free(ty)) = sides[1 - at].1 else {
                continue;
            };
            let unsigned = integer(ty).is_some_and(|int| !int.signed);
            let Some(number) = self.written_number(sides[at].0).filter(|n| *n < 0) else {
                continue;
            };
            if reads_all && unsigned {
                let ty = render_type(ty);
                let message = format!(
                    "the number {number} is outside of the range of `{ty}`, the type of the value \
                     beside it; cast that value to a signed type, `(x as i64)`"
                );
                self.report(message, sides[at].0.span(), LITERAL_RANGE_CODE);
            }
        }
    }
}
