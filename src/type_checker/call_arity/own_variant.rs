// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `Ok(4).unwrap_or(1)` beside a function `Ok` of the file or of an import.
//!
//! The call names the function, and where its result has the method that is what runs. Any other
//! result has no such method: the back ends took the call for the variant of that name, so the
//! function did not run and nothing said it.

use crate::ast::Node;
use crate::diagnostics::Diagnostic;
use crate::eval::callees::Callees;
use crate::eval::sum_methods::{has_method, is_sum_method};
use crate::type_checker::diag_from_span;

/// Refuse the method of a function that has the name of a variant and gives no such sum.
pub(super) fn check(
    (receiver, method): (&Node, &str),
    callees: &Callees,
    (src, file): (&str, Option<&str>),
    errors: &mut Vec<Diagnostic>,
) {
    let mut call = receiver;
    while let Node::Paren(inner, _) = call {
        call = inner;
    }
    let Node::Call { callee, span, .. } = call else {
        return;
    };
    if !matches!(callee.as_str(), "Some" | "Ok" | "Err") || !is_sum_method(method) {
        return;
    }
    let Some((_, result)) = callees.declared_at(callee, *span) else {
        return;
    };
    if result.is_none_or(|ret| !has_method(&ret, method)) {
        let message = format!(
            "`{callee}(..)` calls the function `{callee}` here, whose result has no method \
             `{method}`: give the function another name to build the variant `{callee}`"
        );
        errors.push(diag_from_span(src, file, message, *span, "E2003"));
    }
}
