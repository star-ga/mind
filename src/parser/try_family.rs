// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which family a postfix `?` takes from the result type of the function around it.

use super::{P, ParseError};
use crate::ast::TypeAnn;

impl P<'_> {
    /// `Result` (`false`) or `Option` (`true`), also behind a type alias.
    pub(super) fn family(&self, ty: &TypeAnn) -> Option<bool> {
        match ty {
            TypeAnn::Generic { name, .. } if name == "Result" => Some(false),
            TypeAnn::Generic { name, .. } if name == "Option" => Some(true),
            TypeAnn::Named(name) => self.try_aliases.get(name).copied(),
            _ => None,
        }
    }

    /// Resolve the desugar family of a postfix `?` from the enclosing fn's
    /// declared return type (W1.5f), or reject it. Returns `Ok(true)` for an
    /// `Option<..>`-returning fn (`Some`/`None` family), `Ok(false)` for a
    /// `Result<..>`-returning fn (`Ok`/`Err` family), and a parse error for any
    /// other return type (including a fn with no `-> T`). Runs BEFORE the `?`
    /// byte is consumed so the diagnostic points at the operator.
    pub(super) fn try_family(&self) -> Result<bool, ParseError> {
        match self.current_fn_ret.as_ref().and_then(|t| self.family(t)) {
            Some(is_option) => Ok(is_option),
            None => Err(self.err(
                "the `?` operator can only be used inside a function whose return \
                 type is `Result<T, E>` or `Option<T>`"
                    .into(),
            )),
        }
    }
}
