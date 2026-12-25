// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The names that a node reads, each with the bindings that are in scope there.
//!
//! A binding ends with the block, loop, branch or match arm that holds it.

use std::collections::BTreeSet;

use crate::ast::{Literal, Node, Pattern, Span};
use crate::type_checker::nerve_walk;

/// The names that `pattern` binds.
fn binds<'a>(pattern: &'a Pattern, scope: &mut Vec<&'a str>) {
    match pattern {
        Pattern::Ident(name) => scope.push(name),
        Pattern::EnumVariant { args, .. } => args.iter().for_each(|p| binds(p, scope)),
        Pattern::Tuple(parts) => parts.iter().for_each(|p| binds(p, scope)),
        Pattern::EnumStruct { fields, .. } => fields.iter().for_each(|(_, p)| binds(p, scope)),
        Pattern::Literal(_) | Pattern::Wildcard => {}
    }
}

/// The places in `value` of the names that a binding of `value` itself hides.
pub(crate) fn hidden_reads<'a>(value: &'a Node) -> BTreeSet<(usize, usize)> {
    let mut hidden = BTreeSet::new();
    walk(
        value,
        &mut Vec::new(),
        &mut |name: &'a str, span: Span, bound: &[&'a str]| {
            if bound.contains(&name) {
                hidden.insert((span.start(), span.end()));
            }
        },
    );
    hidden
}

/// Call `read` for each name that `node` reads. `scope` holds the bindings around `node`; a
/// `let` adds its names for what follows it in its block.
pub(super) fn walk<'a, R>(node: &'a Node, scope: &mut Vec<&'a str>, read: &mut R)
where
    R: FnMut(&'a str, Span, &[&'a str]),
{
    let outer = scope.len();
    match node {
        Node::Lit(Literal::Ident(name), span) => read(name, *span, scope),
        Node::Let { name, value, .. } => {
            walk(value, scope, read);
            scope.truncate(outer);
            scope.push(name);
            return;
        }
        Node::LetTuple { names, value, .. } => {
            walk(value, scope, read);
            scope.truncate(outer);
            scope.extend(names.iter().map(String::as_str));
            return;
        }
        Node::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            walk(cond, scope, read);
            for branch in [Some(then_branch), else_branch.as_ref()]
                .into_iter()
                .flatten()
            {
                let before = scope.len();
                branch.iter().for_each(|stmt| walk(stmt, scope, read));
                scope.truncate(before);
            }
        }
        Node::For {
            var,
            start,
            end,
            body,
            ..
        } => {
            walk(start, scope, read);
            walk(end, scope, read);
            scope.push(var);
            body.iter().for_each(|stmt| walk(stmt, scope, read));
        }
        Node::ForEach {
            var,
            collection,
            body,
            ..
        } => {
            walk(collection, scope, read);
            scope.push(var);
            body.iter().for_each(|stmt| walk(stmt, scope, read));
        }
        Node::Match {
            scrutinee, arms, ..
        } => {
            walk(scrutinee, scope, read);
            for arm in arms {
                let before = scope.len();
                binds(&arm.pattern, scope);
                if let Some(guard) = &arm.guard {
                    walk(guard, scope, read);
                }
                walk(&arm.body, scope, read);
                scope.truncate(before);
            }
        }
        Node::Closure(closure, _) => {
            scope.extend(closure.params.iter().map(|p| p.name.as_str()));
            closure.body.iter().for_each(|stmt| walk(stmt, scope, read));
        }
        _ => nerve_walk::for_each_child(node, &mut |child| walk(child, scope, read)),
    }
    scope.truncate(outer);
}
