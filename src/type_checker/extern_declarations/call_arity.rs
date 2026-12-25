// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2005 for a call of a C function with a wrong number of arguments.
//!
//! The back end writes the call with the declared parameters, so a call with another number of
//! operands passed `mindc check` and was refused only by the tools of the build, without a
//! position. A function with `...` takes its declared parameters at least.

use std::collections::{BTreeMap, BTreeSet};

use super::nerve_walk;
use crate::ast::{ExternBinding, FnDefData, Node, Span};

/// Each call of a function of an `extern` block of `items` that has a wrong number of arguments,
/// with the message and the place. A name that a function or a module `let` has too is left
/// alone, and so is one that the function of the call binds itself: the call can be of that one.
/// A call that writes a module before the name is not one of the C function, and says so.
pub(super) fn wrong_calls(items: &[Node], src: &str) -> Vec<(String, Span)> {
    let mut declared: BTreeMap<&str, (usize, bool)> = BTreeMap::new();
    let mut own: BTreeSet<&str> = BTreeSet::new();
    let mut bound: BTreeSet<(usize, usize)> = BTreeSet::new();
    module_lets(items, &mut own);
    for item in items {
        nerve_walk::walk(item, &mut |node| match node {
            Node::ExternBlock { binding, fns, .. } if *binding != ExternBinding::Address => {
                for f in fns {
                    declared.insert(f.name.as_str(), (f.params.len(), f.is_varargs));
                }
            }
            Node::FnDef(def, _) => {
                own.insert(def.name.as_str());
                calls_of_own_names(def, &mut bound);
            }
            _ => {}
        });
    }
    let mut found = Vec::new();
    for item in items {
        nerve_walk::walk(item, &mut |node| {
            let Node::Call { callee, args, span } = node else {
                return;
            };
            let name = callee.as_str();
            let free = !own.contains(name) && !bound.contains(&(span.start(), span.end()));
            let Some(&(count, varargs)) = declared.get(name).filter(|_| free) else {
                return;
            };
            if args.len() == count || (varargs && args.len() > count) {
                return;
            }
            let written = src.get(span.start()..span.end()).unwrap_or_default();
            let written = written.split('(').next().unwrap_or_default().trim();
            let path = written.strip_suffix(name);
            let msg = if path.is_some_and(|path| path.ends_with('.') || path.ends_with("::")) {
                format!(
                    "`{written}` and the `extern` function `{name}` of this module have one name, \
                     and a call of `{written}` here would be the C function: rename one of them"
                )
            } else {
                let least = if varargs { "at least " } else { "" };
                format!(
                    "extern fn `{name}` takes {least}{count} argument(s); this call passes {}: \
                     write one argument for each declared parameter",
                    args.len()
                )
            };
            found.push((msg, *span));
        });
    }
    found
}

/// The names of the `let`s of the module itself and of its inner modules.
fn module_lets<'a>(items: &'a [Node], names: &mut BTreeSet<&'a str>) {
    for item in items {
        match item {
            Node::Let { name, .. } => {
                names.insert(name.as_str());
            }
            Node::Block { stmts, .. } => module_lets(stmts, names),
            _ => {}
        }
    }
}

/// The place of each call in `def` of a name that `def` binds: a parameter, a `let`, a loop
/// variable or a name of a pattern.
fn calls_of_own_names(def: &FnDefData, found: &mut BTreeSet<(usize, usize)>) {
    let mut names: BTreeSet<String> = def.params.iter().map(|p| p.name.clone()).collect();
    for stmt in &def.body {
        nerve_walk::walk(stmt, &mut |node| match node {
            Node::Let { name, .. }
            | Node::For { var: name, .. }
            | Node::ForEach { var: name, .. } => {
                names.insert(name.clone());
            }
            Node::LetTuple { names: parts, .. } => names.extend(parts.iter().cloned()),
            Node::Match { arms, .. } => {
                let mut parts = Vec::new();
                for arm in arms {
                    crate::type_checker::pattern_bound_idents(&arm.pattern, &mut parts);
                }
                names.extend(parts);
            }
            _ => {}
        });
    }
    for stmt in &def.body {
        nerve_walk::walk(stmt, &mut |node| {
            if let Node::Call { callee, span, .. } = node {
                if names.contains(callee) {
                    found.insert((span.start(), span.end()));
                }
            }
        });
    }
}
