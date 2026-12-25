// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A constant that is defined through itself, `const A: i64 = B + 1; const B: i64 = A;`.
//!
//! The order of constants is free, so a cycle is the one order that has no value. Each constant
//! of the cycle gets its own diagnostic with the way back to it. A program runs without a cycle
//! that no code of the file reads: `mindc check` warns of it, and the build accepts it.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Module, Node, Span};
use crate::eval::closures::node_children_ref;
use crate::type_checker::nerve_walk::walk;
use crate::type_checker::{Pretty, Severity, TYPE_ERR_CODE, diag_from_span};

pub(in crate::type_checker) fn check(
    items: &[Node],
    src: &str,
    file: Option<&str>,
    errors: &mut Vec<Pretty>,
) {
    #[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
    of_project(items, src, file, errors);
    let reread = super::REREAD.take();
    let mut found = Vec::new();
    cycles(items, &reread, &mut found);
    if found.is_empty() {
        return;
    }
    let used = used(items);
    found.retain(|(_, name, _, new)| *new || used.contains(name));
    found.sort_by_key(|(span, ..)| span.start());
    for (span, name, way, _) in found {
        let message = format!("const `{name}` is defined through itself: {way}");
        errors.push(diag_from_span(src, file, message, span, TYPE_ERR_CODE));
    }
}

/// The same through the constants of other modules, `const A: i64 = right.B + 1;` against
/// `const B: i64 = left.A + 1;`. The project table has each value under its complete name, so a
/// read of one that is on such a cycle is refused at its place.
#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
fn of_project(items: &[Node], src: &str, file: Option<&str>, errors: &mut Vec<Pretty>) {
    use crate::project::active_module_table::owned_consts::{key, written_owner};
    let mut reads: BTreeMap<String, Span> = BTreeMap::new();
    for item in items {
        walk(item, &mut |node| {
            if let Node::Lit(Literal::Ident(name), span) = node {
                if let Some(Some(owner)) = written_owner(*span, name) {
                    reads.entry(key(&owner, name)).or_insert(*span);
                }
            }
        });
    }
    let value = crate::ir::project_consts::project_const_value;
    let mut values: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut open: Vec<String> = reads.keys().cloned().collect();
    while let Some(name) = open.pop() {
        if values.contains_key(&name) {
            continue;
        }
        let mut names = Vec::new();
        if let Some(node) = value(&name) {
            walk(&node, &mut |node| {
                if let Node::Lit(Literal::Ident(name), _) = node {
                    names.extend(value(name).map(|_| name.clone()));
                }
            });
        }
        open.extend(names.iter().cloned());
        values.insert(name, names);
    }
    let read: BTreeMap<&str, Vec<&str>> = values
        .iter()
        .map(|(name, to)| (name.as_str(), to.iter().map(String::as_str).collect()))
        .collect();
    for (name, span) in &reads {
        if let Some(way) = way_back(name, &read) {
            let shown = |name: &str| format!("`{}`", name.trim_start_matches("crate."));
            let way: Vec<_> = way.iter().map(|name| shown(name)).collect();
            let message = format!(
                "const {} is defined through itself: {}; give one of these constants a value",
                shown(name),
                way.join(" -> ")
            );
            errors.push(diag_from_span(src, file, message, *span, TYPE_ERR_CODE));
        }
    }
}

/// `found`, the diagnostics of a file, with a warning for each cycle when none of them is an error.
/// The cycles of a file without an error are those that nothing reads. For `mindc check` alone: a
/// build stops at each diagnostic of the type check.
pub(crate) fn with_unread(
    mut found: Vec<Pretty>,
    module: &Module,
    src: &str,
    file: Option<&str>,
) -> Vec<Pretty> {
    if found.iter().any(|d| d.severity == Severity::Error) {
        return found;
    }
    // `lib.K` is no constant of this file.
    #[cfg(feature = "cross-module-imports")]
    let _file_scope = crate::type_checker::cross_module_types::seen::file_scope(module);
    let mut unread = Vec::new();
    cycles(&module.items, &[], &mut unread);
    unread.sort_by_key(|(span, ..)| span.start());
    for (span, name, way, _) in unread {
        let message = format!(
            "const `{name}` is defined through itself: {way}; no code of this file reads it, a later release refuses it"
        );
        let warning = diag_from_span(src, file, message, span, TYPE_ERR_CODE);
        found.push(Pretty {
            severity: Severity::Warning,
            ..warning
        });
    }
    found
}

/// A constant that is defined through itself: its position, its name, the way back to it, and
/// whether a value of the cycle was refused before the second reading (`reread`).
type Cycle<'a> = (Span, &'a str, String, bool);

fn cycles<'a>(items: &'a [Node], reread: &[Span], found: &mut Vec<Cycle<'a>>) {
    let mut own: BTreeMap<&str, (&Node, Span)> = BTreeMap::new();
    for item in items {
        match item {
            Node::Const {
                name, value, span, ..
            } => {
                own.insert(name, (&**value, *span));
            }
            Node::Block { stmts, .. } => cycles(stmts, reread, found),
            _ => {}
        }
    }
    let mut read: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (&name, &(value, _)) in &own {
        let mut names = Vec::new();
        collect(value, &mut names);
        names.retain(|name| own.contains_key(name));
        if !names.is_empty() {
            read.insert(name, names);
        }
    }
    for &name in read.keys() {
        if let Some(way) = way_back(name, &read) {
            let new = way.iter().any(|name| reread.contains(&own[name].0.span()));
            let way: Vec<_> = way.iter().map(|name| format!("`{name}`")).collect();
            found.push((own[name].1, name, way.join(" -> "), new));
        }
    }
}

/// The names that the code of the file reads, directly or through the value of a constant.
fn used(items: &[Node]) -> BTreeSet<&str> {
    let mut values: BTreeMap<&str, Vec<&Node>> = BTreeMap::new();
    let mut blocks = vec![items];
    let mut open: Vec<&str> = Vec::new();
    while let Some(items) = blocks.pop() {
        for item in items {
            match item {
                Node::Const { name, value, .. } => values.entry(name).or_default().push(value),
                Node::Block { stmts, .. } => blocks.push(stmts),
                _ => walk(item, &mut |node| {
                    if let Node::Lit(Literal::Ident(name), _) = node {
                        open.push(name);
                    }
                }),
            }
        }
    }
    let mut used = BTreeSet::new();
    while let Some(name) = open.pop() {
        if used.insert(name) {
            for &value in values.get(name).into_iter().flatten() {
                collect(value, &mut open);
            }
        }
    }
    used
}

/// The names that lowering reads for the value `node`. A form that may bind a name of its own is
/// not entered.
fn collect<'a>(node: &'a Node, names: &mut Vec<&'a str>) {
    match node {
        Node::Lit(Literal::Ident(name), span) => {
            if !super::with_module(*span, name) {
                names.push(name);
            }
        }
        Node::Paren(..)
        | Node::Neg { .. }
        | Node::Not { .. }
        | Node::BitNot { .. }
        | Node::As { .. }
        | Node::Binary { .. }
        | Node::Logical { .. }
        | Node::Bitwise { .. }
        | Node::ArrayLit { .. }
        | Node::Call { .. } => {
            for child in node_children_ref(node) {
                collect(child, names);
            }
        }
        _ => {}
    }
}

/// The shortest way from `name` back to `name`, or `None` when there is none.
fn way_back<'a>(name: &'a str, read: &BTreeMap<&'a str, Vec<&'a str>>) -> Option<Vec<&'a str>> {
    let mut from: BTreeMap<&str, &str> = BTreeMap::new();
    let mut open = std::collections::VecDeque::from([name]);
    while let Some(at) = open.pop_front() {
        for &next in read.get(at).into_iter().flatten() {
            if next == name {
                let mut way = vec![name, at];
                while let Some(&before) = from.get(way[way.len() - 1]) {
                    way.push(before);
                }
                way.reverse();
                return Some(way);
            }
            if !from.contains_key(next) {
                from.insert(next, at);
                open.push_back(next);
            }
        }
    }
    None
}
