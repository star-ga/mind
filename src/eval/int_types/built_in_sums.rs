// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare `Some(..)`, `Ok(..)` or `Err(..)` in a file where an enum has a variant of that name.
//!
//! The name decides nothing there. At a place with the written type `Option<T>` or
//! `Result<T, E>` the call builds that value, and this pass writes the enum in front of it. At
//! every other place it stays bare, and the checker refuses it
//! (`type_checker::resolve::bare_variants`).

use std::collections::BTreeSet;

use super::variants::{enum_of, sum, target};
use super::{Engine, Typer};
use crate::ast::{Node, Span, TypeAnn};
use crate::eval::sum_methods::{has_method, is_sum_method, prelude_variant};

/// The constructors with a value of the built-in enums.
const CONSTRUCTORS: [&str; 3] = ["Some", "Ok", "Err"];

/// Each constructor that the program has as a variant of an enum `E::X` of its own too; none
/// where an enum of the program replaces a built-in one.
pub(super) fn doubled(variants: &BTreeSet<String>) -> BTreeSet<&'static str> {
    let owner = |key: &str| enum_of(key).rsplit("::").next().map(str::to_string);
    let built_in = |key: &String| matches!(owner(key).as_deref(), Some("Option" | "Result"));
    if variants.iter().any(built_in) {
        return BTreeSet::new();
    }
    let known = |name: &&str| {
        variants
            .iter()
            .any(|v| v.rsplit("::").next() == Some(*name))
    };
    CONSTRUCTORS.into_iter().filter(known).collect()
}

impl Typer<'_> {
    /// Can `receiver.method(..)` be a method of the built-in sum that `receiver`, a call with the
    /// name of its variant, builds? A function of the program with that name and with a result
    /// that has the method is what the call names.
    pub(super) fn of_variant(&self, receiver: &Node, method: &str) -> bool {
        let result = |callee: &str, span| self.decls.callee(callee, span)?.ret;
        let function = match receiver {
            Node::Call { callee, span, .. } => result(callee, *span),
            _ => None,
        };
        let has = |ret: TypeAnn| has_method(&self.decls.resolve(&ret), method);
        is_sum_method(method) && !function.is_some_and(has)
    }

    /// Can the type of a place decide what a bare call builds?
    pub(super) fn placed(&self) -> bool {
        let doubled = || self.engine != Engine::Updates && !self.decls.doubled().is_empty();
        self.shared().is_some() || doubled() || self.has_two_sums()
    }

    /// `Result::Err` for a doubled `Err` at a place of type `Result<T, E>`.
    pub(super) fn built_in_at(&mut self, name: &str, span: Span, want: &TypeAnn) -> Option<String> {
        if !self.placed() || !self.decls.doubled().contains(name) {
            return None;
        }
        let of = sum(prelude_variant(name)?.0);
        let (TypeAnn::Generic { name: owner, .. }, TypeAnn::Generic { name: wanted, .. }) =
            (&of, target(want))
        else {
            return None;
        };
        if owner != wanted {
            return None;
        }
        let variant = format!("{owner}::{name}");
        self.built_in
            .insert((span.start(), span.end()), variant.clone());
        Some(variant)
    }
}
