// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number above the largest `i64` in base 16, 8 or 2, where no type is written.
//!
//! Such a literal writes 64 bits, and so does a constant with one: in a place with a written type
//! and in a mask they are right as they are. Where the program calculates with the number (`x <
//! 0xF000000000000000`, a quotient, a shift to the right), in `Some(..)` and on one of two ways,
//! 0.10 reads the bits as an `i64`, a number below 0. It builds with a warning until 0.11, which
//! refuses the form as it refuses a decimal number there (E2408).
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::Stores;
use super::super::types::{Ty, above_i64, const_value, integer};
use super::{Joined, LITERAL_RANGE_CODE};
use crate::ast::{BinOp, Literal, Node, Span, TypeAnn};
use crate::diagnostics::{HIGH_BITS, LOOP_BOUND, VALUE_CHANGE_CODE};
use crate::doc::render_type;

/// A literal above the largest `i64`, or the name of a constant with one.
pub(in super::super) struct High {
    pub(in super::super) at: Span,
    pub(in super::super) number: u64,
    /// It is written in base 16, 8 or 2.
    pub(in super::super) bits: bool,
}

/// The number that the text at the start of `text` writes, when it is over `i64::MAX`.
pub(super) fn wide_number(text: &str) -> Option<u64> {
    let (radix, digits) = match radix(text) {
        Some(radix) => (radix, &text[2..]),
        None => (10, text),
    };
    let digits = digits.chars().filter(|c| *c != '_');
    let digits: String = digits.take_while(|c| c.is_digit(radix)).collect();
    let number = u64::from_str_radix(&digits, radix).ok();
    number.filter(|n| *n > i64::MAX as u64)
}

/// The base of a number that is written in another one than ten.
pub(in super::super) fn radix(text: &str) -> Option<u32> {
    match text.get(..2)? {
        "0x" | "0X" => Some(16),
        "0o" | "0O" => Some(8),
        "0b" | "0B" => Some(2),
        _ => None,
    }
}

impl Stores<'_> {
    pub(super) fn mask(&self, value: &Node, depth: usize) -> bool {
        match value {
            Node::Paren(inner, _) => self.mask(inner, depth),
            Node::Lit(Literal::Int(_), span) => radix(self.text_at(*span)).is_some(),
            Node::Lit(Literal::Ident(name), _) if depth < 8 && self.bound(name).is_none() => {
                const_value(name).is_some_and(|value| self.mask(&value, depth + 1))
            }
            _ => false,
        }
    }

    /// Is `value` the name of a constant that is a decimal number over the limit? Alone it is a
    /// `u64`, as the literal is.
    pub(in super::super) fn names_number(&self, value: &Node) -> bool {
        match value {
            Node::Paren(inner, _) => self.names_number(inner),
            Node::Lit(Literal::Ident(_), _) => self.decimal_over(value),
            _ => false,
        }
    }

    /// Is `value` decided by a decimal number over the limit?
    pub(in super::super) fn decimal_over(&self, value: &Node) -> bool {
        self.over(value, 0).is_some_and(|high| !high.bits)
    }

    /// `value` goes where no type is written: it is computed and kept as an `i64`. A name takes a
    /// literal that stands alone as a `u64`, so `direct` admits it, and a constant with one.
    pub(in super::super) fn wide_untyped(
        &mut self,
        value: &Node,
        found: &Ty,
        place: &str,
        direct: bool,
    ) {
        if *found == Ty::Int && self.steps(value, &TypeAnn::ScalarI64, false) {
            return;
        }
        // Beside a typed value on the other way the bits are an `i64` too.
        let way = matches!(value, Node::If { .. } | Node::Match { .. }) && *found != Ty::High;
        if way && matches!(found, Ty::Is(ty) | Ty::Free(ty) if *ty == TypeAnn::ScalarI64) {
            if let Some(high) = self.over(value, 0).filter(|high| high.bits) {
                self.high_bits(high.at, high.number, "i64");
            }
        }
        let alone = || above_i64(value) || self.mask(value, 0) || self.names_number(value);
        if *found == Ty::High && !(direct && alone()) {
            self.refuse_over(value, place, "i64");
        }
    }

    /// Refuse `value` at `place` of the type `ty` when a literal over the limit decides it.
    pub(in super::super) fn refuse_over(&mut self, value: &Node, place: &str, ty: &str) {
        let Some(High { at, number, bits }) = self.over(value, 0) else {
            return;
        };
        if bits {
            return self.high_bits(at, number, ty);
        }
        let message = format!(
            "{place} of type `{ty}` cannot hold the number {number}: the largest `i64` is \
             9223372036854775807; write `{number}u64` for an unsigned value, or \
             `{number}u64 as i64` for the `i64` with the same 64 bits"
        );
        self.report(message, at, LITERAL_RANGE_CODE);
    }

    /// Is `node` such a literal beside a value of the type `ty`, in a calculation or an order that
    /// reads its bits? `wide_operands` judges an order and a quotient.
    pub(super) fn bits_beside(&mut self, how: Joined, node: &Node, ty: &TypeAnn) -> bool {
        let high = self.over(node, 0).filter(|_| above_i64(node));
        let Some(High { at, number, .. }) = high.filter(|high| high.bits) else {
            return false;
        };
        match how {
            Joined::Compared | Joined::Bits => return false,
            Joined::Ordered | Joined::Calculated(BinOp::Div | BinOp::Mod) => {}
            // Beside 32 bits it has 64 bits of its own, and the result is right.
            Joined::Calculated(_) if integer(ty).is_none_or(|of| of.bits > 16) => {}
            Joined::Calculated(_) => self.high_bits(at, number, &render_type(ty)),
        }
        true
    }

    /// Is `value` such a literal as the bound of a loop over `ty`? A loop counts with the number,
    /// so it has another warning; the name of a constant has its bits there too.
    pub(super) fn counted(&mut self, value: &Node, found: &Ty, ty: &str) -> bool {
        let high = self.over(value, 0).filter(|_| *found == Ty::High);
        let literal =
            high.filter(|high| above_i64(value) && radix(self.text_at(high.at)).is_some());
        let Some(High { at, number, .. }) = literal else {
            return false;
        };
        let message = format!(
            "`{}` {LOOP_BOUND} `{ty}`, and {HIGH_BITS} {number}, which is refused \
             there; write `as u64` behind the other bound",
            self.text_at(at)
        );
        self.report(message, at, VALUE_CHANGE_CODE);
        true
    }

    /// Warn at the bits of `number`, which are read as a value of the type `ty` at `at`.
    pub(in super::super) fn high_bits(&mut self, at: Span, number: u64, ty: &str) {
        let written = self.text_at(at).trim_end().to_string();
        // Beside 8 or 16 bits a literal has these; the name of a constant keeps its 64 bits.
        let cut = radix(&written).is_some() && matches!(ty, "u8" | "i8" | "u16" | "i16");
        let ty = if cut { ty } else { "i64" };
        let message = format!(
            "`{written}` has the bits of an `{ty}` here, and {HIGH_BITS} {number}, which is \
             refused; write `{written} as {ty}` for these bits, or `{written} as u64` for the number"
        );
        self.report(message, at, VALUE_CHANGE_CODE);
    }
}
