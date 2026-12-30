// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A warning for a computed number of a type that its place in a collection does not hold: the
//! place keeps its low bits.

use super::Stores;
use super::types::{Ty, fault, integer};
use crate::ast::{Node, TypeAnn};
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
    /// The literal rule of a place for the argument `at` of a `kind<..>` of the type `of`, which gets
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
            let (ty, place) = (part, super::range::PART);
            let judged = self.literal_place(value, part)
                || self.refuse_known(value, super::Want { ty, place });
            if !judged {
                self.warn_cut(value, found, part);
            }
        }
    }

    /// The key `key` of a read of the map or the set `of`: the literal rule of its place.
    pub(super) fn literal_key(&mut self, of: &Ty, key: &Node) {
        let Ty::Is(of) = of else {
            return;
        };
        if let Some(ty) = argument(of, "map", 0).or_else(|| argument(of, "set", 0)) {
            self.literal_place(key, ty);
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
