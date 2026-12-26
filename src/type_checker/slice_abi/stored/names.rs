// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names in scope of the store check.

use super::Stores;
use super::foreign;
use super::types::Ty;

pub(super) struct Bound {
    pub(super) name: String,
    pub(super) ty: Ty,
    /// The type stands in the source, so an assignment has to fit it.
    pub(super) written: bool,
    /// The value, when the source fixes it: an immutable `let` that nothing assigns.
    pub(super) constant: Option<foreign::Constant>,
}

impl Stores<'_> {
    pub(super) fn bind(&mut self, name: &str, ty: Ty, written: bool) {
        self.names.push(Bound {
            name: name.to_string(),
            ty,
            written,
            constant: None,
        });
    }

    pub(super) fn bound(&self, name: &str) -> Option<&Bound> {
        self.names.iter().rev().find(|bound| bound.name == name)
    }
}
