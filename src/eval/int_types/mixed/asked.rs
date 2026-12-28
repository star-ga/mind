// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which functions the check types for the numbers that a type does not hold (`unheld`).
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::held::ends;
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
        _ => is_length(node),
    }
}

/// Is `node` the length of a list, a map or a text? It is an `i64` that is never below 0.
pub(super) fn is_length(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_length(inner),
        Node::MethodCall { method, .. } => matches!(method.as_str(), "len" | "length"),
        Node::Call { callee, .. } => callee.ends_with("_len"),
        _ => false,
    }
}

/// Can `value` be a sum that does not say each payload?
fn opens_a_sum(value: &Node) -> bool {
    ends(value).into_iter().any(|end| match end {
        Node::Lit(Literal::Ident(name), _) => matches!(name.as_str(), "None" | "Option::None"),
        Node::Call { callee, .. } => {
            matches!(callee.rsplit("::").next(), Some("Some" | "Ok" | "Err"))
        }
        _ => false,
    })
}

/// Can the first value of a variable be an integer whose type another value does not have?
fn may_be_typed(value: &Node) -> bool {
    !matches!(
        value,
        Node::Lit(Literal::Str(_) | Literal::Float(_), _)
            | Node::ArrayLit { .. }
            | Node::MapLit { .. }
            | Node::SetLit { .. }
            | Node::StructLit { .. }
            | Node::Logical { .. }
            | Node::Not { .. }
    )
}

/// Can `src` have an integer that is no `i64`? A type that it writes, or one of an import.
pub(super) fn has_other_integers(src: &str) -> bool {
    let words = [
        "u64", "u32", "u16", "u8", "i32", "i16", "i8", "usize", "import", "use ",
    ];
    words.iter().any(|word| src.contains(word))
}

/// Each such place of `module`, whose text is `src`.
pub(crate) fn unheld_places(module: &Module, src: &str) -> Vec<Unheld> {
    if !has_other_integers(src) {
        return Vec::new();
    }
    let asks = |node: &Node| match node {
        Node::For { start, end, .. } => !is_wide(start) || !is_wide(end),
        Node::Let {
            mutable: true,
            ann: None,
            value,
            ..
        } => opens_a_sum(value) || may_be_typed(value),
        Node::MethodCall { method, .. } => method == "unwrap_or",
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
