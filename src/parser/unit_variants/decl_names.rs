// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A struct or an enum with the name of an integer type of 8 or 16 bits crashed the program, and
//! one with the name `string` was read as a text, or a text as one of its values.
//!
//! A function named like a word that begins a statement, as `print` or `assert`, is right: the
//! statement that looks like its call is refused, by the type check (`statement_words`).
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use super::Refusal;
use crate::ast::{Node, Span};
use crate::eval::closures::node_children_ref;

/// The names of built-in types that a declaration does not take: a value of a struct with one of
/// them crashed, or its method read a text. A struct with the name of another built-in type can be
/// built and read, and an annotation with that name still means the built-in type.
const BUILT_IN_TYPES: [&str; 5] = ["i16", "i8", "string", "u16", "u8"];

pub(in crate::parser) fn names_a_built_in_type(name: &str) -> bool {
    BUILT_IN_TYPES.contains(&name)
}

/// The name, the word and the place of a `struct` or an `enum`.
fn declared(node: &Node) -> Option<(&str, &'static str, Span)> {
    match node {
        Node::StructDef { name, span, .. } => Some((name, "struct", *span)),
        Node::EnumDef { name, span, .. } => Some((name, "enum", *span)),
        _ => None,
    }
}

fn visit(node: &Node, out: &mut Vec<Refusal>) {
    if let Some((name, kind, span)) = declared(node) {
        if names_a_built_in_type(name) {
            let message = format!(
                "`{name}` is the name of a built-in type, and each `: {name}` means that type: \
                 give the {kind} another name"
            );
            out.push((span, "E2001", message));
        }
        return;
    }
    match node {
        Node::FnDef(function, _) => check(&function.body, out),
        Node::ImplBlock { methods, .. } => check(methods, out),
        Node::Closure(closure, _) => check(&closure.body, out),
        _ => node_children_ref(node)
            .into_iter()
            .for_each(|n| visit(n, out)),
    }
}

pub(super) fn check(nodes: &[Node], out: &mut Vec<Refusal>) {
    nodes.iter().for_each(|n| visit(n, out));
}
