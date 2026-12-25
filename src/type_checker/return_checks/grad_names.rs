// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001 for a name in `grad(.., wrt=[y])` that nothing in its function or its module binds.
//!
//! The type of a `grad` tells the same at the top of a script. In a function that type is not
//! judged, so the gradient of the unknown name was left out without a word.

use std::collections::BTreeSet;

use super::super::{Pretty, TYPE_ERR_CODE, diag_from_span, nerve_walk::walk};
use crate::ast::{Module, Node, Pattern};

const UNKNOWN: &str = "unknown tensor `";

/// Is `message` a report of this rule?
#[cfg(feature = "cross-module-imports")]
pub(super) fn is_unknown_tensor(message: &str) -> bool {
    message.starts_with(UNKNOWN)
}

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errs: &mut Vec<Pretty>) {
    let mut functions = Vec::new();
    let mut outside = BTreeSet::new();
    split(&module.items, &mut functions, &mut outside);
    for function in functions {
        let mut asked = Vec::new();
        walk(function, &mut |node| {
            if let Node::CallGrad { wrt, span, .. } = node {
                asked.extend(wrt.iter().map(|name| (name, *span)));
            }
        });
        if asked.is_empty() {
            continue;
        }
        // Each name that the function binds anywhere counts: the order is not judged here.
        let mut known = outside.clone();
        walk(function, &mut |node| bound(node, &mut known));
        for (name, span) in asked {
            if !known.contains(name.as_str()) {
                let text = format!("{UNKNOWN}{name}` in `wrt`");
                errs.push(diag_from_span(src, file, text, span, TYPE_ERR_CODE));
            }
        }
    }
}

/// The functions of the module, and the names that it binds outside of them.
fn split<'a>(items: &'a [Node], functions: &mut Vec<&'a Node>, outside: &mut BTreeSet<&'a str>) {
    for item in items {
        match item {
            Node::FnDef(..) => functions.push(item),
            Node::Block { stmts, .. } => split(stmts, functions, outside),
            Node::ImplBlock { methods, .. } => split(methods, functions, outside),
            _ => bound(item, outside),
        }
    }
}

/// The names that `node` itself binds.
fn bound<'a>(node: &'a Node, names: &mut BTreeSet<&'a str>) {
    match node {
        Node::Let { name, .. } | Node::Const { name, .. } => {
            names.insert(name);
        }
        Node::For { var, .. } | Node::ForEach { var, .. } => {
            names.insert(var);
        }
        Node::LetTuple { names: parts, .. } => names.extend(parts.iter().map(String::as_str)),
        Node::FnDef(def, _) => names.extend(def.params.iter().map(|p| p.name.as_str())),
        Node::Closure(closure, _) => names.extend(closure.params.iter().map(|p| p.name.as_str())),
        Node::Match { arms, .. } => arms.iter().for_each(|arm| in_pattern(&arm.pattern, names)),
        _ => {}
    }
}

fn in_pattern<'a>(pattern: &'a Pattern, names: &mut BTreeSet<&'a str>) {
    match pattern {
        Pattern::Ident(name) => {
            names.insert(name);
        }
        Pattern::EnumVariant { args, .. } | Pattern::Tuple(args) => {
            args.iter().for_each(|part| in_pattern(part, names));
        }
        Pattern::EnumStruct { fields, .. } => {
            fields.iter().for_each(|(_, part)| in_pattern(part, names));
        }
        Pattern::Literal(_) | Pattern::Wildcard => {}
    }
}
