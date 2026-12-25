// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The items of a file as the derive reads them. `module NAME { … }` parses to a block, so a
//! declaration inside one stands beside the others: it can be derived, and its name can collide.

use std::collections::BTreeSet;

use crate::ast::Node;

/// The items of the file, those of each `module` block in its place.
pub(super) fn flat(items: &[Node]) -> Vec<&Node> {
    let mut out = Vec::with_capacity(items.len());
    push(items, &mut out);
    out
}

fn push<'a>(items: &'a [Node], out: &mut Vec<&'a Node>) {
    for item in items {
        match item {
            Node::Block { stmts, .. } => push(stmts, out),
            _ => out.push(item),
        }
    }
}

/// Take out the constants that start at one of `consumed`, wherever they stand.
pub(super) fn remove(items: &mut Vec<Node>, consumed: &BTreeSet<usize>) {
    if consumed.is_empty() {
        return;
    }
    items.retain(
        |item| !matches!(item, Node::Const { span, .. } if consumed.contains(&span.start())),
    );
    for item in items {
        if let Node::Block { stmts, .. } = item {
            remove(stmts, consumed);
        }
    }
}
