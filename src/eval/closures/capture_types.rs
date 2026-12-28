// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of the field that holds a captured value.
//!
//! Inside of its closure a captured name is a field of a hidden record. An integer keeps its width
//! and its sign there, so `(a + 20) / 2` with a captured `a: u8` has the value that it has outside
//! of the closure. The field had 64 bits, and the calculation did not wrap.
//
// Rust today; the MIND replacement is the closure pass of the self-hosted front end.

use crate::ast::{Module, Span, TypeAnn};
#[cfg(feature = "std-surface")]
use crate::eval::int_types::{NamesAt, names_at};

/// What each closure of a module captures, with the types that the pass over the numbers gives to
/// the names at that place.
#[cfg(feature = "std-surface")]
pub(super) struct Captures(NamesAt);

#[cfg(feature = "std-surface")]
impl Captures {
    pub(super) fn of(module: &Module) -> Self {
        Self(names_at(module))
    }

    /// The type of the field for `name`, which the closure at `span` captures.
    pub(super) fn field(&self, span: Span, name: &str) -> TypeAnn {
        let names = self.0.get(&(span.start(), span.end()));
        match names.and_then(|names| names.get(name)) {
            Some(Some(ty)) if other_integer(ty) => ty.clone(),
            _ => TypeAnn::ScalarI64,
        }
    }
}

/// Is `ty` an integer of another width or sign than `i64`?
#[cfg(feature = "std-surface")]
fn other_integer(ty: &TypeAnn) -> bool {
    let word = matches!(ty, TypeAnn::Named(name) if matches!(name.as_str(), "u64" | "usize"));
    word || crate::eval::declared_width::narrow_scalar_kind(ty).is_some()
}

/// Without the integer types of the std surface each field has 64 bits.
#[cfg(not(feature = "std-surface"))]
pub(super) struct Captures;

#[cfg(not(feature = "std-surface"))]
impl Captures {
    pub(super) fn of(_: &Module) -> Self {
        Self
    }

    pub(super) fn field(&self, _: Span, _: &str) -> TypeAnn {
        TypeAnn::ScalarI64
    }
}
