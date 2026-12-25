// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which value is a push of std into a variable, the path of a variable, and the warnings.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Module, Node, Pattern, Span};
use crate::diagnostics::{PUSH_ALIAS_CODE, Severity};
use crate::type_checker::slice_abi::std_callee;
use crate::type_checker::{Pretty, diag_from_span, nerve_walk};

/// A push whose result went elsewhere: the path it changed, its place and the words.
pub(super) struct Open {
    pub(super) path: String,
    pub(super) at: (usize, usize),
    pub(super) message: String,
}

/// Is `value` a push of std into a variable or a field path of one?
pub(super) fn push_of(own: &BTreeSet<String>, value: &Node) -> Option<Open> {
    let (callee, args, span) = match value {
        Node::Paren(inner, _) => return push_of(own, inner),
        Node::Call { callee, args, span } => (callee.as_str(), args, *span),
        _ => return None,
    };
    let one = match callee {
        "string_push_byte" | "string_push_str" | "string_push_i64" => None,
        "vec_push" => Some("list"),
        "map_insert" => Some("map"),
        _ => return None,
    };
    if own.contains(callee) || !std_callee(callee, span) {
        return None;
    }
    let path = path(args.first()?)?;
    let copy = match one {
        Some(kind) => format!("both names mean one {kind}"),
        None => format!("write string_slice({path}, 0, string_len({path})) for a copy"),
    };
    Some(Open {
        message: format!("changes `{path}` itself; {copy}"),
        at: (span.start(), span.end()),
        path,
    })
}

/// `name` or `name.field..`, the path of a variable.
pub(super) fn path(node: &Node) -> Option<String> {
    match node {
        Node::Lit(Literal::Ident(name), _) => Some(name.clone()),
        Node::FieldAccess {
            receiver, field, ..
        } => Some(format!("{}.{field}", path(receiver)?)),
        Node::Paren(inner, _) | Node::Ref { inner, .. } => path(inner),
        _ => None,
    }
}

/// How a statement leaves the list that it ends.
pub(super) enum Jump {
    Return,
    Break,
    Continue,
}

pub(super) fn jump(node: &Node) -> Option<Jump> {
    match node {
        Node::Return { .. } => Some(Jump::Return),
        Node::Break { .. } => Some(Jump::Break),
        Node::Continue { .. } => Some(Jump::Continue),
        Node::Block { stmts, .. } => stmts.last().and_then(jump),
        _ => None,
    }
}

/// The names that the statement declares for the list that it stands in.
pub(super) fn declared(statement: &Node) -> Vec<&str> {
    match statement {
        Node::Let { name, .. } | Node::Const { name, .. } => vec![name.as_str()],
        Node::LetTuple { names, .. } => names.iter().map(String::as_str).collect(),
        _ => Vec::new(),
    }
}

/// The names that `pattern` binds.
pub(super) fn bound(pattern: &Pattern) -> Vec<&str> {
    match pattern {
        Pattern::Ident(name) => vec![name.as_str()],
        Pattern::EnumVariant { args: parts, .. } | Pattern::Tuple(parts) => {
            parts.iter().flat_map(bound).collect()
        }
        Pattern::EnumStruct { fields, .. } => fields.iter().flat_map(|(_, p)| bound(p)).collect(),
        Pattern::Literal(_) | Pattern::Wildcard => Vec::new(),
    }
}

/// The names of the functions that the program declares.
pub(super) fn own_functions(module: &Module) -> BTreeSet<String> {
    let mut own = BTreeSet::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            if let Node::FnDef(fd, _) = node {
                own.insert(fd.name.clone());
            }
        });
    }
    own
}

/// One warning for each push, in the order of the source.
pub(super) fn report(
    found: BTreeMap<(usize, usize), String>,
    src: &str,
    file: Option<&str>,
    errors: &mut Vec<Pretty>,
) {
    for ((start, end), message) in found {
        let span = Span::new(start, end);
        let mut warning = diag_from_span(src, file, message, span, PUSH_ALIAS_CODE);
        warning.severity = Severity::Warning;
        errors.push(warning);
    }
}
