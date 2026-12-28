// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `tensor.rand(..)` in a program that runs. No back end has a source of random numbers for it, so
//! the artifact held zeros. The interpreter draws the numbers, and `mindc check` accepts the form.

use crate::ast::{Module, Node};
use crate::diagnostics::{Diagnostic, Span};
use crate::type_checker::nerve_walk::walk;

const CODE: &str = "lower.random_tensor";
const MESSAGE: &str = "`tensor.rand` draws its elements only in the interpreter: a built program \
     would hold zeros; write the elements as a literal, or calculate them from a seed in a loop";

/// The refusal of each `tensor.rand` of `module` for a runnable artifact.
pub(crate) fn blockers(module: &Module, src: &str, file: Option<&str>) -> Vec<Diagnostic> {
    let mut found = Vec::new();
    for item in &module.items {
        walk(item, &mut |node| {
            if let Node::CallTensorRand { span, .. } = node {
                let at = Span::from_offsets(src, span.start(), span.end(), file);
                found.push(Diagnostic::error("lower", CODE, MESSAGE).with_span(at));
            }
        });
    }
    found
}
