// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `sqrt` takes a float. With an integer the build called a function that does not exist.
//
// Rust today; the MIND replacement is the call rule of the self-hosted checker.

use super::super::{
    ARG_CLASS_MISMATCH_CODE, ClassCtx, Pretty, ScalarClass, confident_scalar_class, diag_from_span,
    intra_lookup_fn, scalar_class_of_ann,
};
use crate::ast::Node;

mod number_rules;

/// The name of the number function that `callee` means in the file under check.
#[cfg(feature = "std-surface")]
pub(in crate::type_checker) fn number_fn(callee: &str) -> Option<&'static str> {
    number_rules::meant(callee).map(|found| found.0)
}

/// The class of the value of a call: the declared result of a function of the file, or the
/// class of the arguments of a number function.
pub(in crate::type_checker) fn call_class(
    callee: &str,
    args: &[Node],
    ctx: &ClassCtx,
) -> Option<ScalarClass> {
    match intra_lookup_fn(callee) {
        Some(sig) => sig.ret_type.as_ref().and_then(scalar_class_of_ann),
        None => number_rules::result_class(callee, args, ctx),
    }
}

/// The rules of the calls with a float: the number functions, and `sqrt(x)`, refused where `x`
/// is an integer by its declaration, a literal or a cast.
pub(in crate::type_checker) fn check(
    node: &Node,
    ctx: &ClassCtx,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let Node::Call { callee, args, span } = node else {
        return;
    };
    number_rules::check(callee, args, *span, ctx, src, file, errs);
    let [arg] = args.as_slice() else {
        return;
    };
    // `sqrt` is a reserved name, so no function of the program has it (E2031).
    if callee != "sqrt"
        || intra_lookup_fn(callee).is_some()
        || confident_scalar_class(arg, ctx) != Some(ScalarClass::Int)
    {
        return;
    }
    let at = arg.span();
    let written = src.get(at.start()..at.end()).unwrap_or("x").trim();
    let written = match arg {
        Node::Binary { .. } => format!("({written})"),
        _ => written.to_string(),
    };
    let message = format!(
        "`sqrt` takes a float and this is an integer value (RFC 0011 has no implicit \
         conversion); write `sqrt({written} as f64)`"
    );
    errs.push(diag_from_span(
        src,
        file,
        message,
        at,
        ARG_CLASS_MISMATCH_CODE,
    ));
}
