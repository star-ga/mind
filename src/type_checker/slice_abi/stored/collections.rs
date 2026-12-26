// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A warning for a literal above the largest number of the place with a written integer type
//! that takes it, and for a computed number of a type that the place does not hold: the place
//! keeps its low bits. Nothing is refused here. A negative number and a literal that writes its
//! bits (`0xFF`) have none.

use super::Stores;
use super::types::{Ty, fault, integer};
use crate::ast::{Literal, Node, TypeAnn};
use crate::diagnostics::{NARROWING_CODE, SIGN_CHANGE_CODE};
use crate::doc::render_type;

/// The type argument `at` of `of`, a `kind<..>`, also behind a borrow.
fn argument<'t>(of: &'t TypeAnn, kind: &str, at: usize) -> Option<&'t TypeAnn> {
    match of {
        TypeAnn::Ref { target, .. } => argument(target, kind, at),
        TypeAnn::Generic { name, args } if name == kind => args.get(at),
        _ => None,
    }
}

impl Stores<'_> {
    /// Warn where `value` is a literal that an integer type `ty` under 64 bits does not hold.
    pub(super) fn warn_over(&mut self, value: &Node, ty: &TypeAnn) {
        let mut node = value;
        while let Node::Paren(inner, _) = node {
            node = inner;
        }
        let Node::Lit(Literal::Int(n), span) = node else {
            return;
        };
        let Some(int) = integer(ty).filter(|int| int.bits < 64) else {
            return;
        };
        let largest = (1i64 << (int.bits - u32::from(int.signed))) - 1;
        let text = self.src.get(span.start()..span.end()).unwrap_or_default();
        let bits = ["0x", "0X", "0b", "0B", "0o", "0O"]
            .iter()
            .any(|prefix| text.starts_with(prefix));
        if *n <= largest || bits {
            return;
        }
        let ty = render_type(ty);
        let message = format!(
            "the number {n} is above the largest `{ty}`, {largest}: this place keeps its low {} \
             bits; write `{n} as {ty}` to say so",
            int.bits
        );
        self.report(message, *span, NARROWING_CODE);
    }

    /// [`Self::warn_over`] for the argument `at` of a `kind<..>` of the type `of`, which gets
    /// `value` of the type `found`.
    pub(super) fn warn_part(
        &mut self,
        of: Option<&Ty>,
        (kind, at): (&str, usize),
        (value, found): (&Node, &Ty),
    ) {
        let Some(Ty::Is(of)) = of else {
            return;
        };
        if let Some(part) = argument(of, kind, at) {
            let (ty, place) = (part, "a part");
            if !self.refuse_range(value, super::Want { ty, place }) {
                self.warn_cut(value, found, part);
            }
        }
    }

    /// Warn where a number that only the run knows has a type that `part` does not hold: the
    /// part keeps its low bits. A constant is judged by its value.
    fn warn_cut(&mut self, value: &Node, found: &Ty, part: &TypeAnn) {
        let narrow = integer(part).is_some_and(|int| int.bits < 64);
        if !narrow || self.constant_judged(value, part).is_some() {
            return;
        }
        let Some(words) = fault(part, found, false, self.fields) else {
            return;
        };
        let (from, to) = (words.found, render_type(part));
        let message = format!(
            "this value of type `{from}` is cut to `{to}`, the type of its place in the \
             collection: write `as {to}` to say so, or declare the collection with `{from}`"
        );
        let code = match words.code {
            SIGN_CHANGE_CODE => SIGN_CHANGE_CODE,
            _ => NARROWING_CODE,
        };
        self.report(message, value.span(), code);
    }
}
