// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which functions the check types for the numbers that a type does not hold (`unheld`).
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::unheld::Unheld;
use super::{State, noted};
use crate::ast::{Literal, Module, Node};
use crate::type_checker::nerve_walk::any;

/// Is `node` the bound of a range that is an `i64` by its form?
fn is_wide(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_wide(inner),
        Node::Lit(Literal::Int(n), _) => *n >= 0,
        Node::Neg { operand, .. } => is_wide(operand),
        Node::MethodCall { method, .. } => matches!(method.as_str(), "len" | "length"),
        Node::Call { callee, .. } => callee.ends_with("_len"),
        _ => false,
    }
}

/// Is `value` a sum that does not say each payload?
fn opens_a_sum(value: &Node) -> bool {
    match value {
        Node::Paren(inner, _) => opens_a_sum(inner),
        Node::Lit(Literal::Ident(name), _) => matches!(name.as_str(), "None" | "Option::None"),
        Node::Call { callee, .. } => {
            matches!(callee.rsplit("::").next(), Some("Some" | "Ok" | "Err"))
        }
        _ => false,
    }
}

/// Each such place of `module`.
pub(crate) fn unheld_places(module: &Module) -> Vec<Unheld> {
    let asks = |node: &Node| match node {
        Node::For { start, end, .. } => !is_wide(start) || !is_wide(end),
        Node::Let {
            mutable: true,
            ann: None,
            value,
            ..
        } => opens_a_sum(value),
        _ => false,
    };
    // Only such a function is typed here: every other one pays for this walk alone.
    if !module.items.iter().any(|item| any(item, &asks)) {
        return Vec::new();
    }
    let asked = |at: usize| any(&module.items[at], &asks);
    let mut state = State::default();
    state.unheld.asked = true;
    let found = noted(module, &asked, state).unheld;
    found.kept.into_values().collect()
}
