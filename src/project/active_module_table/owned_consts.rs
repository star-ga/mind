// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The constants of a project by their complete name, `crate.lib.K`.
//!
//! Lowering writes the value of a constant in place of its name. A bare name is not enough: two
//! modules may declare `K`, and the value of `K` may read a constant of its own module that the
//! reader declares too. Each value here names the constants of its module completely.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Module, Node};
use crate::eval::closures::node_children_mut;

/// The complete name of the constant `name` of the module `owner`.
pub(crate) fn key(owner: &str, name: &str) -> String {
    format!("{owner}.{name}")
}

/// Does a module that the lowered one imports declare the constant `name`? The bare names of
/// the project table are no answer: they hold the constants of every module.
pub(crate) fn imported(name: &str) -> bool {
    let current = crate::qualified_enums::current_module_path();
    super::collision_targets(current.as_deref()).is_some_and(|targets| {
        targets.iter().any(|owner| {
            crate::ir::project_consts::project_const_value(&key(owner, name)).is_some()
        })
    })
}

fn declared<'a>(items: &'a [Node], out: &mut Vec<(&'a str, &'a Node)>) {
    for item in items {
        match item {
            Node::Const { name, value, .. } => out.push((name, value)),
            Node::Block { stmts, .. } => declared(stmts, out),
            _ => {}
        }
    }
}

fn complete(node: &mut Node, owner: &str, own: &BTreeSet<&str>) {
    if let Node::Lit(Literal::Ident(name), _) = node
        && own.contains(name.as_str())
    {
        *name = key(owner, name);
    }
    for child in node_children_mut(node) {
        complete(child, owner, own);
    }
}

/// Add each constant of `parsed` to `values` under its complete name, and give the bare names of
/// `values` the same value.
pub(in crate::project) fn add(parsed: &[(String, Module)], values: &mut BTreeMap<String, Node>) {
    let mut bare = BTreeSet::new();
    for (owner, module) in parsed {
        let mut found = Vec::new();
        declared(&module.items, &mut found);
        let own: BTreeSet<&str> = found.iter().map(|(name, _)| *name).collect();
        for (name, value) in found {
            let mut value = value.clone();
            complete(&mut value, owner, &own);
            if values.contains_key(name) && bare.insert(name) {
                values.insert(name.to_string(), value.clone());
            }
            values.insert(key(owner, name), value);
        }
    }
}
