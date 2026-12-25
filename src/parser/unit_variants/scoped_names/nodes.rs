// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the walk over the names asks about one node.

use std::collections::BTreeSet;

use crate::ast::{Literal, Node};
use crate::eval::closures::node_children_ref;

/// Does `node` read or write the variable `name`, also in a closure or a function inside?
pub(super) fn uses(node: &Node, name: &str) -> bool {
    let here = match node {
        Node::Lit(Literal::Ident(found), _) => found == name,
        Node::Call { callee, .. } => callee == name,
        Node::Assign { name: found, .. } => found == name,
        Node::MethodCall { method, .. } => method == name,
        _ => false,
    };
    let body = match node {
        Node::FnDef(function, _) => &function.body[..],
        Node::Closure(closure, _) => &closure.body[..],
        _ => &[],
    };
    here || body.iter().any(|n| uses(n, name))
        || node_children_ref(node).into_iter().any(|n| uses(n, name))
}

/// Is `node` a function, or is one inside of it?
pub(super) fn has_function(node: &Node) -> bool {
    matches!(node, Node::FnDef(..)) || node_children_ref(node).into_iter().any(has_function)
}

/// The variable that a place as `a.b[i]` starts with.
pub(super) fn root(node: &Node) -> Option<&str> {
    match node {
        Node::Lit(Literal::Ident(name), _) => Some(name),
        Node::Paren(inner, _) | Node::Ref { inner, .. } => root(inner),
        Node::FieldAccess { receiver, .. } | Node::IndexAccess { receiver, .. } => root(receiver),
        _ => None,
    }
}

/// The names of the functions of the file, outside of other functions.
pub(super) fn functions(items: &[Node], names: &mut BTreeSet<String>) {
    for item in items {
        match item {
            Node::FnDef(function, _) => _ = names.insert(function.name.clone()),
            Node::ExternBlock { fns, .. } => names.extend(fns.iter().map(|f| f.name.clone())),
            Node::Block { stmts, .. } => functions(stmts, names),
            _ => {}
        }
    }
}

/// The names of the constants and of the unit variants of the file.
pub(super) fn file_values(items: &[Node], names: &mut Vec<String>) {
    for item in items {
        match item {
            Node::Const { name, .. } | Node::ExternConst { name, .. } => {
                names.push(name.clone());
            }
            Node::EnumDef { variants, .. } => {
                let unit = variants
                    .iter()
                    .filter(|v| v.payload.is_empty() && v.field_names.is_empty());
                names.extend(unit.map(|v| v.name.clone()));
            }
            Node::Block { stmts, .. } => file_values(stmts, names),
            _ => {}
        }
    }
}

/// The places of the functions of one block that no other statement of it names.
pub(super) fn unused_functions(statements: &[Node], places: &mut BTreeSet<(usize, usize)>) {
    for (at, statement) in statements.iter().enumerate() {
        let Node::FnDef(function, span) = statement else {
            continue;
        };
        let mut others = statements.iter().enumerate().filter(|(i, _)| *i != at);
        if !others.any(|(_, other)| uses(other, &function.name)) {
            places.insert((span.start(), span.end()));
        }
    }
}
