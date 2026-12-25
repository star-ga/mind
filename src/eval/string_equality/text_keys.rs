// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which keys of a set or map literal are strings.
//!
//! The lowering of a literal has no declared type at hand, and a string key that
//! is there already must be written in place. A key that the analysis proves a
//! string is marked for the lowering. The interpreter runs no set or map literal
//! and gets no mark.

use crate::ast::{Literal, Module, Node};

/// The callee a string key of a literal is wrapped in for lowering.
const TEXT_KEY: &str = "__mind_text_key";

/// Whether `module` declares a struct `String` of its own: a method on that name is not of std.
pub(super) fn own_string(module: &Module) -> bool {
    module
        .items
        .iter()
        .any(|item| matches!(item, Node::StructDef { name, .. } if name == "String"))
}

/// Whether another module of the project declares the struct `name` (`String` or `q.String`) with
/// other fields than the string of std: a value of it is a record, and no text.
pub(super) fn foreign_string(name: &str) -> bool {
    crate::ir::with_global_enums(|g| {
        let found = g
            .qualified_structs
            .get(name)
            .or_else(|| g.structs.get(name));
        found.is_some_and(|(names, types)| {
            let fields = names.iter().map(String::as_str).zip(types);
            !super::std_string_fields(fields)
        })
    })
}

/// The string key that `node` marks.
pub(crate) fn text_key(node: &Node) -> Option<&Node> {
    match node {
        Node::Call { callee, args, .. } if callee == TEXT_KEY => args.first(),
        _ => None,
    }
}

/// The key expressions of a set or map literal, none for another node.
pub(super) fn keys(node: &Node) -> Vec<&Node> {
    match node {
        Node::SetLit { elements, .. } => elements.iter().collect(),
        Node::MapLit { entries, .. } => entries.iter().map(|(key, _)| key).collect(),
        _ => Vec::new(),
    }
}

pub(super) fn keys_mut(node: &mut Node) -> Vec<&mut Node> {
    match node {
        Node::SetLit { elements, .. } => elements.iter_mut().collect(),
        Node::MapLit { entries, .. } => entries.iter_mut().map(|(key, _)| key).collect(),
        _ => Vec::new(),
    }
}

pub(super) fn mark(key: &mut Node) {
    let span = key.span();
    let inner = std::mem::replace(key, Node::Lit(Literal::Int(0), span));
    *key = Node::Call {
        callee: TEXT_KEY.to_string(),
        args: vec![inner],
        span,
    };
}
