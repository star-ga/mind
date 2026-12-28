// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number that the source fixes without writing it in the place is in the range of that place.
//!
//! A constant without a written type has a known value. A literal in the place itself is judged by
//! `wide::literal_range`. The counter of a loop keeps the warning of its type: an `if` or a `break`
//! can keep the store from the values that do not fit. A calculation wraps at the width of its
//! type: `let m: u64 = 0 - 1;` is the largest `u64`.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::types::{Ty, above_i64, integer};
use super::wide::LITERAL_RANGE_CODE;
use super::{Stores, Want};
use crate::ast::{BinOp, Node, TypeAnn};
use crate::diagnostics::VALUE_CHANGE_CODE;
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

impl Stores<'_> {
    /// Refuse the constant `node`, which has no written type, at a narrower place whose type does
    /// not hold its value; `true` when it was.
    pub(super) fn refuse_known(&mut self, node: &Node, want: Want) -> bool {
        // A place of 64 bits and the other sign keeps the warning of its type.
        let narrow = integer(want.ty).is_some_and(|int| int.bits < 64);
        let Some((low, high)) = range(want.ty).filter(|_| narrow) else {
            return false;
        };
        if self.constant_judged(node, want.ty) != Some(false) {
            return false;
        }
        let (place, ty) = (want.place, render_type(want.ty));
        let message = format!(
            "{place} of type `{ty}` cannot hold the value of this constant, the range is {low} to \
             {high}: write the cast `as {ty}` for the low bits"
        );
        self.report(message, node.span(), TYPE_ERR_CODE);
        true
    }

    /// The operands of `/`, `%` or an order: a number below zero beside a `u64`. `/` and `%` read it as
    /// the large number with the same bits. An order has the right answer, one for each value, and
    /// gets a warning.
    pub(super) fn below_zero(&mut self, op: BinOp, sides: [(&Node, &Ty); 2]) {
        let divides = matches!(op, BinOp::Div | BinOp::Mod);
        let orders = matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge);
        if !divides && !orders {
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
            let why = format!(
                "the number {number} is outside of the range of `{ty}`, the type of the value \
                 beside it"
            );
            let (message, code) = match orders {
                true => (
                    format!(
                        "{why}, so this comparison has one answer; compare a signed value, \
                         `(x as i64)`; release 0.11 refuses it ({LITERAL_RANGE_CODE})"
                    ),
                    VALUE_CHANGE_CODE,
                ),
                false => (
                    format!("{why}; cast that value to a signed type, `(x as i64)`"),
                    LITERAL_RANGE_CODE,
                ),
            };
            self.report(message, value.span(), code);
        }
    }
}
