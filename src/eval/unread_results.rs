// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions whose end may give no value of their result type, and whose value a call may read.
//!
//! `fn put(o: Bag) -> Bag { o.ids.insert(1, 5) }` is called for the insert, and one that ends in a
//! `print` for the text. Where each call drops
//! the value, the end gives a 0 that nothing reads. Where a call may read it, the end stops the
//! program (`local_qualifier::stop_ends`). A call that cannot be followed counts as a read.

use std::collections::BTreeSet;

use super::reads::{drops, drops_in, target};
use super::{ends_with, functions, value_reads};
use crate::ast::{FnDefData, Module, Node};
use crate::eval::struct_resolver::build_field_access_types;
use crate::type_checker::lowering_refusals::COLLECTION_MUTATORS;
use crate::type_checker::nerve_walk;

/// Does `def` have a result type and a call of a mutator, and does the text show an end that may
/// give no value? A look at the last statements: most files have no such function.
pub(crate) fn may_drop(def: &FnDefData) -> bool {
    let mutates = |node: &Node| {
        matches!(node, Node::MethodCall { method, .. }
            if COLLECTION_MUTATORS.contains(&method.as_str()))
    };
    def.ret_type.is_some()
        && def.body.last().is_some_and(open_form)
        && def.body.iter().any(|stmt| nerve_walk::any(stmt, &mutates))
}

fn open_form(last: &Node) -> bool {
    let list = |stmts: &[Node]| stmts.last().is_none_or(open_form);
    match last {
        Node::Paren(inner, _) => open_form(inner),
        Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => list(stmts),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => list(then_branch) || else_branch.as_ref().is_none_or(|other| list(other)),
        Node::Match { arms, .. } => arms.iter().any(|arm| open_form(&arm.body)),
        Node::MethodCall { method, .. } => COLLECTION_MUTATORS.contains(&method.as_str()),
        Node::Let { .. } | Node::LetTuple { .. } | Node::Print { .. } | Node::Assert { .. } => true,
        Node::Assign { .. } | Node::IndexAssign { .. } | Node::FieldAssign { .. } => true,
        Node::While { .. } | Node::For { .. } | Node::ForEach { .. } => true,
        _ => false,
    }
}

/// May a call of `module`, or of another file of the program, read the value of its function
/// `name`? A function that ends in a call of it hands the value on to its own calls.
pub(crate) fn may_be_read(module: &Module, name: &str) -> bool {
    let of = || BTreeSet::from([name.to_string()]);
    !value_reads(module, BTreeSet::new(), of(), &|_, _, _| false)
        .1
        .is_empty()
        || handing_on(module, name)
            .iter()
            .any(|name| read_far(name) || unseen_methods(module).any(|m| is_method(name, &m)))
}

/// `name` and the functions of `module` that end in a call of one of them: the call of another file
/// that reads their value reads that of `name`.
fn handing_on(module: &Module, name: &str) -> BTreeSet<String> {
    let types = build_field_access_types(module);
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let mut names = BTreeSet::from([name.to_string()]);
    let mut known = 0;
    while known != names.len() {
        known = names.len();
        for (of, def) in &defs {
            let hands_on = |node: &Node| {
                target(node, &types).is_some_and(|(callee, _)| names.contains(&callee))
            };
            if ends_with(def.body.last(), &hands_on, false) {
                names.insert(of.clone());
            }
        }
    }
    names
}

/// Does a mutator end `def` on one of its ways? The check of the types takes what it gives for the
/// value of the function.
pub(crate) fn ends_with_mutator(def: &FnDefData) -> bool {
    super::stores_at_end(&def.body, Some(&BTreeSet::new()), false)
}

/// The methods whose value `module` reads where no line shows the record.
fn unseen_methods(module: &Module) -> impl Iterator<Item = String> {
    let types = build_field_access_types(module);
    let (mut found, mut unread) = (Vec::new(), BTreeSet::new());
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            match node {
                Node::FnDef(def, _) => drops(&def.body, def.ret_type.is_none(), &mut unread),
                node => drops_in(node, false, &mut unread),
            }
            if let Node::MethodCall { method, span, .. } = node {
                if !types.contains_key(span) {
                    found.push((method.clone(), (span.start(), span.end())));
                }
            }
        });
    }
    found.retain(|(_, at)| !unread.contains(at));
    let found: BTreeSet<String> = found.into_iter().map(|(method, _)| method).collect();
    found.into_iter()
}

/// Is `name` the name of a method `method`, as [`functions`] writes it?
fn is_method(name: &str, method: &str) -> bool {
    (name.strip_suffix(method)).is_some_and(|owner| owner.ends_with('_'))
}

#[cfg(not(feature = "cross-module-imports"))]
fn read_far(_name: &str) -> bool {
    false
}

#[cfg(feature = "cross-module-imports")]
fn read_far(name: &str) -> bool {
    let reads = |read: &str| match read.strip_prefix('.') {
        Some(method) => is_method(name, method),
        None => read == name,
    };
    crate::project::active_module_table::with(|table| {
        table.is_some_and(|table| table.any_read_far(reads))
    })
}

/// Has `module` a function with a result type whose text shows an end or a `return;` without a value?
/// Most programs have none, and pay for no more than this look.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn any_shows_open(module: &Module) -> bool {
    let leaves = |node: &Node| matches!(node, Node::Return { value: None, .. });
    let open = |def: &FnDefData| {
        def.ret_type.is_some()
            && (def.body.last().is_none_or(open_form)
                || def.body.iter().any(|stmt| nerve_walk::any(stmt, &leaves)))
    };
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    defs.into_iter().any(|(_, def)| open(def))
}

/// The functions of other files whose value a call of `module` reads, and `.method` for a method
/// of a record that no line shows.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn far_reads(module: &Module) -> BTreeSet<String> {
    let calls = super::plain_reads(module, BTreeSet::new(), &|_, _, _| true);
    let named = calls.into_iter().map(|(name, _)| name);
    let methods = unseen_methods(module).map(|method| format!(".{method}"));
    named.chain(methods).collect()
}
