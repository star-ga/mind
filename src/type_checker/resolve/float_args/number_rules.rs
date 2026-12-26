// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The arguments and the result of `abs`, `min`, `max`, `pow`, `gcd` and `clamp`
//! (`crate::number_fns`), where the program gives no function of that name.
//
// Rust today; the MIND replacement is the call rule of the self-hosted checker.

use super::super::super::{
    ARG_CLASS_MISMATCH_CODE, ClassCtx, Pretty, ScalarClass, confident_scalar_class, diag_from_span,
    struct_bindings,
};
use crate::ast::{Node, Span};
use crate::number_fns::{NumberFn, find, unclaimed};

/// The function that `callee` means here: none where the file or an import has the name.
fn meant(callee: &str) -> Option<&'static NumberFn> {
    let found = find(callee).filter(|_| unclaimed(callee))?;
    #[cfg(feature = "cross-module-imports")]
    if super::super::super::cm_lookup_fn(callee).is_some() {
        return None;
    }
    Some(found)
}

/// The class of the result of `callee(args)`: that of the arguments.
pub(super) fn result_class(callee: &str, args: &[Node], ctx: &ClassCtx) -> Option<ScalarClass> {
    meant(callee)?;
    let classes = args.iter().map(|arg| confident_scalar_class(arg, ctx));
    let classes: Vec<_> = classes.collect();
    if classes.contains(&Some(ScalarClass::Float)) {
        return Some(ScalarClass::Float);
    }
    let int = classes.iter().all(|c| *c == Some(ScalarClass::Int));
    int.then_some(ScalarClass::Int)
}

/// Refuse a call with another number of arguments, a float for `gcd` or `pow`, or an integer
/// beside a float.
pub(super) fn check(
    callee: &str,
    args: &[Node],
    span: Span,
    ctx: &ClassCtx,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let Some(found) = meant(callee) else {
        return;
    };
    let mut refuse = |message: String, at: Span, code| {
        errs.push(diag_from_span(src, file, message, at, code));
    };
    if args.len() != found.arity {
        let message = format!(
            "function `{callee}` expects {} argument(s); got {}",
            found.arity,
            args.len()
        );
        return refuse(message, span, "E2005");
    }
    let float = |arg: &&Node| confident_scalar_class(arg, ctx) == Some(ScalarClass::Float);
    let Some(first_float) = args.iter().find(float) else {
        return;
    };
    if found.float.is_none() {
        let message = format!(
            "`{callee}` takes integers and this is a float value; write the argument \
             `as i64`, or for a float power import std.detmath and call its `pow`"
        );
        return refuse(message, first_float.span(), ARG_CLASS_MISMATCH_CODE);
    }
    let int = args
        .iter()
        .find(|arg| struct_bindings::int_value(arg, ctx, src));
    if let Some(int) = int {
        let at = int.span();
        let written = src.get(at.start()..at.end()).unwrap_or("x").trim();
        let message = format!(
            "`{callee}` takes all `i64` or all `f64`, and this is an integer value beside a \
             float (RFC 0011 has no implicit conversion); write `({written}) as f64`"
        );
        refuse(message, at, ARG_CLASS_MISMATCH_CODE);
    }
}
