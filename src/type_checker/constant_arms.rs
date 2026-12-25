// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warning `pattern_binds` for a constant of the file as a bare name in a `match` arm that
//! hides no arm: the last one, or one with a guard. The name binds the value, as it did before.
//! A constant that hides an arm is refused by the parser, with the same words (E2301).
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::collections::BTreeSet;

use super::qualified_imports::PATTERN_BINDS_CODE;
use super::{Pretty, diag_from_span, nerve_walk};
use crate::ast::{Module, Node, Pattern};
use crate::diagnostics::Severity;

/// What a constant as a bare name in a pattern does, and what to write.
pub(crate) fn message(name: &str) -> String {
    format!(
        "`{name}` is a constant, and a bare name in a pattern binds every value; write \
         `x if x == {name}`"
    )
}

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Pretty>) {
    let (mut constants, mut variants) = (BTreeSet::new(), BTreeSet::new());
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| match node {
            Node::Const { name, .. } | Node::ExternConst { name, .. } => {
                constants.insert(name.as_str());
            }
            Node::EnumDef { variants: own, .. } => {
                variants.extend(own.iter().map(|v| v.name.as_str()));
            }
            _ => {}
        });
    }
    // A name that is a variant too is read as the variant.
    constants.retain(|name| *name != "None" && !variants.contains(name));
    if constants.is_empty() {
        return;
    }
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::Match { arms, .. } = node else {
                return;
            };
            for (at, arm) in arms.iter().enumerate() {
                let Pattern::Ident(name) = &arm.pattern else {
                    continue;
                };
                let hides = arm.guard.is_none() && at + 1 < arms.len();
                if hides || !constants.contains(name.as_str()) {
                    continue;
                }
                let code = PATTERN_BINDS_CODE;
                let mut warning = diag_from_span(src, file, message(name), arm.span, code);
                warning.severity = Severity::Warning;
                errors.push(warning);
            }
        });
    }
}
