// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call in the value of a constant of another module.
//!
//! The value is lowered where the constant is read, so the call stands there without a line of
//! that file. It is not a call that the compiler makes: where its own file means a function of
//! the program with a name of the runtime, it means that one.

use std::collections::BTreeMap;

use super::super::{LinkNames, Signature, active};
use super::{Callee, FILE, Walk};
use crate::ast::{Module, Node, Span};
use crate::type_checker::nerve_walk;

/// The place and the name of a written call.
type Place = (usize, usize, String);

/// The constant that a call stands in, by its complete name `module.NAME`, and the module and
/// the signature of the function that it means there; `None` for no function of the program.
type InConstant = (String, Option<(String, Signature)>);

/// The calls of the constants at each place where one of them means a function of the program.
/// Two files can write a call at one place.
pub(in crate::project::link_names) type Constants = BTreeMap<Place, Vec<InConstant>>;

/// The calls in the constants of `read`, the parsed modules of the program.
pub(in crate::project::link_names) fn in_constants(
    names: &LinkNames,
    read: &[(String, Module)],
) -> Constants {
    let mut found = Constants::new();
    for (path, module) in read {
        let mut calls = Vec::new();
        calls_of(&module.items, &mut calls);
        if calls.is_empty() {
            continue;
        }
        let written = Walk::of(names, module).file(module).written;
        for (constant, key) in calls {
            let Some(callee) = written.get(&key) else {
                continue;
            };
            if !names.runtime.contains(key.2.as_str()) {
                continue;
            }
            // Only a plain name of the runtime is taken for a call of the compiler.
            let owner = callee.found.as_ref().map_or(path, |(owner, _)| owner);
            let mut program = names.program.get(&key.2).into_iter().flatten();
            let meant = program.find(|f| callee.symbol == key.2 && f.module == *owner);
            let meant = meant.map(|f| (f.module.clone(), f.signature.clone()));
            let of_place: &mut Vec<InConstant> = found.entry(key).or_default();
            of_place.push((format!("{path}.{constant}"), meant));
        }
    }
    found.retain(|_, of_place| of_place.iter().any(|(_, meant)| meant.is_some()));
    found
}

/// The calls in the values of the constants of `items`; a `module` block is transparent.
fn calls_of(items: &[Node], out: &mut Vec<(String, Place)>) {
    for item in items {
        match item {
            Node::Const { name, value, .. } => nerve_walk::walk(value.as_ref(), &mut |node| {
                if let Node::Call { callee, span, .. } = node {
                    let place = (span.start(), span.end(), callee.clone());
                    out.push((name.clone(), place));
                }
            }),
            Node::Block { stmts, .. } => calls_of(stmts, out),
            _ => {}
        }
    }
}

/// What the open file says about the call of `callee` at `span`: `None` without an open file,
/// `Some(None)` for a call that no source line holds.
pub(super) fn written(callee: &str, span: Span) -> Option<Option<Callee>> {
    let key = (span.start(), span.end(), callee.to_string());
    let found = FILE.with(|f| f.borrow().as_ref().map(|f| f.written.get(&key).cloned()))?;
    let in_file = found.is_some();
    let held = active().and_then(|n| of_constant(n.in_constants.get(&key)?, in_file));
    Some(match held {
        Some(meant) => meant.map(|meant| Callee {
            symbol: callee.to_string(),
            found: Some(meant),
        }),
        None => found,
    })
}

/// What the call at one place means where a constant holds it; `None` where the open file
/// answers. The constant that is read at this moment stands before the call of the file.
fn of_constant(found: &[InConstant], in_file: bool) -> Option<Option<(String, Signature)>> {
    // Of the constants in flight, by the complete name or the bare one, the innermost holds the
    // call that is lowered now. It stands before the call of the file.
    let depth = |name: &str| {
        let bare = name.rsplit('.').next().unwrap_or(name);
        crate::ir::resolving_depth(name).max(crate::ir::resolving_depth(bare))
    };
    let inner = found.iter().filter_map(|(name, _)| depth(name)).max();
    let mut named = found
        .iter()
        .filter(|(name, _)| inner.is_some() && depth(name) == inner);
    match (named.next(), named.next()) {
        (Some((_, meant)), None) => Some(meant.clone()),
        _ if in_file => None,
        // Read by a name that does not say which: one that means a function.
        _ => found
            .iter()
            .rev()
            .find_map(|(_, meant)| meant.clone())
            .map(Some),
    }
}
