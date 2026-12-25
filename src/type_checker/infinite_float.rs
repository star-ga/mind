// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warning `infinite_float`: a float literal above the largest `f64` value is infinite.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::{Pretty, diag_from_span, nerve_walk};
use crate::ast::{Literal, Module, Node, Pattern, Span};
use crate::diagnostics::{INFINITE_FLOAT_CODE, Severity};

const WORDS: &str = "this float literal is larger than the largest `f64` value (about \
                     1.8e308), so it is infinite";

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Pretty>) {
    let mut warn = |span: Span| {
        let words = WORDS.to_string();
        let mut warning = diag_from_span(src, file, words, span, INFINITE_FLOAT_CODE);
        warning.severity = Severity::Warning;
        errors.push(warning);
    };
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| match node {
            Node::Lit(Literal::Float(value), span) if !value.is_finite() => warn(*span),
            // A pattern holds its literal without a place of its own: the arm is named.
            Node::Match { arms, .. } => {
                let arms = arms.iter().filter(|arm| infinite(&arm.pattern));
                arms.for_each(|arm| warn(arm.span));
            }
            _ => {}
        });
    }
}

fn infinite(pattern: &Pattern) -> bool {
    match pattern {
        Pattern::Literal(Literal::Float(value)) => !value.is_finite(),
        Pattern::EnumVariant { args: parts, .. } | Pattern::Tuple(parts) => {
            parts.iter().any(infinite)
        }
        Pattern::EnumStruct { fields, .. } => fields.iter().any(|(_, p)| infinite(p)),
        _ => false,
    }
}
