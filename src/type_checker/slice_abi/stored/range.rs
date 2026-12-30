// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number that the source fixes without writing it in the place is in the range of that place, and
//! what a report says of each number that is not.
//!
//! A constant without a written type has a known value. A literal in the place itself is judged by
//! `wide::literal_range`. The counter of a loop keeps the warning of its type: an `if` or a `break`
//! can keep the store from the values that do not fit. A calculation wraps at the width of its
//! type: `let m: u64 = 0 - 1;` is the largest `u64`.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::types::{Integer, Ty, above_i64, integer};
use super::wide::{LITERAL_RANGE_CODE, limits};
use super::{Stores, Want};
use crate::ast::{BinOp, Node, TypeAnn};
use crate::diagnostics::{Diagnostic, NARROWING_CODE, VALUE_CHANGE_CODE};
use crate::doc::render_type;
use crate::opt::fold::const_int;
use crate::type_checker::TYPE_ERR_CODE;

/// The place of an element, a key or a value of a collection.
pub(super) const PART: &str = "a part";
/// The place of a key that is only looked up.
pub(super) const KEY: &str = "a key";

/// The least and the largest number of the integer type `ty`.
fn range(ty: &TypeAnn) -> Option<(i128, i128)> {
    let int = integer(ty)?;
    let top = 1i128 << (int.bits - u32::from(int.signed));
    Some((if int.signed { -top } else { 0 }, top - 1))
}

/// The one switch: `true` turns the warning of a number outside of its type into the refusal of
/// release 0.11.
const OUTSIDE_IS_REFUSED: bool = false;

/// What this release does with a number in a place that does not hold it.
pub(super) const PLACE_KEEPS: &str = "these bits are taken now, and ";
const LATER: &str = "release 0.11 refuses it";

/// The words and the code for `said`, what is wrong with such a number and what to write. `now` says
/// what this release does with it.
pub(crate) fn number_outside(said: String, now: &str) -> (String, &'static str) {
    known_outside(said, now, LITERAL_RANGE_CODE)
}

/// [`number_outside`] with the code of the refusal, which a constant has for itself.
pub(super) fn known_outside(said: String, now: &str, code: &'static str) -> (String, &'static str) {
    match OUTSIDE_IS_REFUSED {
        true => (said, code),
        false => (format!("{said}; {now}{LATER} ({code})"), NARROWING_CODE),
    }
}

/// Whether `found` is such a warning.
pub(crate) fn is_number_outside(found: &Diagnostic) -> bool {
    found.code == NARROWING_CODE && found.message.contains(LATER)
}

/// Why the type `ty` does not hold `number`; the caller adds what to write.
pub(super) fn outside(number: i128, of: Integer, ty: &str) -> Option<String> {
    let (low, high) = limits(of);
    match number {
        _ if number > high => Some(format!(
            "the number {number} is above the largest `{ty}`, {high}"
        )),
        _ if number < low => Some(format!(
            "the number {number} is below the smallest `{ty}`, {low}"
        )),
        _ => None,
    }
}

impl Stores<'_> {
    /// Report the constant `node` at a narrower place whose type does not hold its value; `true` when
    /// it was. One with a written type is refused, and so is each one as a part of a collection, but
    /// a key that is only looked up is cut to its type.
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
        let refused = place == PART || place != KEY && self.names_typed_constant(node);
        let (message, code) = match refused {
            true => (message, TYPE_ERR_CODE),
            false => known_outside(message, PLACE_KEEPS, TYPE_ERR_CODE),
        };
        self.report(message, node.span(), code);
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
                false => number_outside(
                    format!("{why}; cast that value to a signed type, `(x as i64)`"),
                    "it is read as the large number with the same bits now, and ",
                ),
            };
            self.report(message, value.span(), code);
        }
    }
}
