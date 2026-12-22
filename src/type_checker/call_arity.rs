// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2005 for a call of a declared function with another number of arguments, in every place.
//!
//! The type inference skips places (the body of a `while` among them), so a call there with a
//! missing argument passed `mindc check`, and the build passed an undefined value. This walk
//! visits each expression of the module, whatever holds it. The callee is the one that the
//! import resolver selects, so a function of a module that the file does not import has no say.

use super::{CALL_ARITY_CODE, diag_from_span};
use crate::ast::{Module, Node};
use crate::diagnostics::Diagnostic;
use crate::eval::callees::Callees;
use crate::eval::type_aliases::LocalTypeAliases;

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Diagnostic>) {
    let aliases = LocalTypeAliases::new(&module.items);
    let callees = Callees::of_module(module, &aliases);
    for item in &module.items {
        super::nerve_walk::walk(item, &mut |node| {
            let Node::Call { callee, args, span } = node else {
                return;
            };
            let Some(arity) = callees.arity(callee, *span).filter(|n| *n != args.len()) else {
                return;
            };
            let got = args.len();
            let message = format!("function `{callee}` expects {arity} argument(s); got {got}");
            let error = diag_from_span(src, file, message, *span, CALL_ARITY_CODE);
            let known = |e: &Diagnostic| e.code == error.code && e.span == error.span;
            if !errors.iter().any(known) {
                errors.push(error);
            }
        });
    }
}
