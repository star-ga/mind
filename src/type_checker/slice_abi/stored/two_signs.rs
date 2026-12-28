// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The two bounds of a loop have one sign.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::Stores;
use super::types::{Ty, integer};
use crate::ast::{Node, Span};
use crate::diagnostics::SIGN_CHANGE_CODE;
use crate::doc::render_type;

impl Stores<'_> {
    /// A signed bound and one of 64 bits without a sign: no integer type holds the rounds of each
    /// such range, and the loop compares the bits of the two.
    pub(super) fn two_signs(&mut self, start: (&Node, &Ty), end: (&Node, &Ty)) {
        let of = |ty: &Ty| match ty {
            Ty::Is(ty) => integer(ty).map(|int| (int.signed, int.bits, render_type(ty))),
            _ => None,
        };
        let (Some(from), Some(to)) = (of(start.1), of(end.1)) else {
            return;
        };
        if from.0 == to.0 || !(from.0 || from.1 == 64) || !(to.0 || to.1 == 64) {
            return;
        }
        let message = format!(
            "the bounds of this loop have the types `{}` and `{}`: write one with `as` so that \
             both have one type, from 0.11 on this is refused (E2004)",
            from.2, to.2
        );
        let at = Span::new(start.0.span().start(), end.0.span().end());
        self.report(message, at, SIGN_CHANGE_CODE);
    }
}
