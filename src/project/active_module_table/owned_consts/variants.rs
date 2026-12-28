// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A variant in the value of a constant is one of the enum of the constant's module.
//!
//! The value is lowered where the constant is read. A reader with an enum of the same name
//! would give the variant its own number, so the variant is written with the key of its owner.

use std::cell::LazyCell;
use std::collections::BTreeMap;

use crate::ast::{Literal, Module, Node};
use crate::eval::closures::node_children_mut;
use crate::ir::GlobalEnums;
use crate::qualified_enums::{GlobalGuard, enum_key};

/// The enums of `items`: name and variant names.
fn enums<'a>(items: &'a [Node], out: &mut BTreeMap<&'a str, Vec<&'a str>>) {
    for item in items {
        match item {
            Node::EnumDef { name, variants, .. } => {
                let names = variants.iter().map(|v| v.name.as_str()).collect();
                out.insert(name, names);
            }
            Node::Block { stmts, .. } => enums(stmts, out),
            _ => {}
        }
    }
}

/// The enum and variant that `written` names among `own`.
fn named<'a>(written: &'a str, own: &BTreeMap<&'a str, Vec<&str>>) -> Option<(&'a str, &'a str)> {
    if let Some((head, variant)) = written.split_once("::") {
        let declares = own.get(head).is_some_and(|all| all.contains(&variant));
        return declares.then_some((head, variant));
    }
    let mut heads = own.iter().filter(|(_, all)| all.contains(&written));
    let (head, _) = heads.next()?;
    heads.next().is_none().then_some((*head, written))
}

fn rewrite(
    node: &mut Node,
    owner: &str,
    own: &BTreeMap<&str, Vec<&str>>,
    project: &LazyCell<GlobalEnums, impl FnOnce() -> GlobalEnums>,
) {
    let written = match node {
        Node::Lit(Literal::Ident(name), _) => Some(name),
        Node::Call { callee, .. } => Some(callee),
        _ => None,
    };
    if let Some(written) = written {
        if let Some((head, variant)) = named(written, own) {
            let _installed = GlobalGuard::install(GlobalEnums::clone(project));
            // Only an enum whose name another module has too has a key of its own.
            if let Some(key) = enum_key(owner, head).filter(|key| key != head) {
                let complete = format!("{key}::{variant}");
                *written = complete;
            }
        }
    }
    for child in node_children_mut(node) {
        rewrite(child, owner, own, project);
    }
}

/// The enums of a module, for each of its constants.
pub(super) type Own<'a> = BTreeMap<&'a str, Vec<&'a str>>;

pub(super) fn enums_of(module: &Module) -> Own<'_> {
    let mut own = Own::new();
    enums(&module.items, &mut own);
    own
}

/// Write each variant of an enum of `own` in `value` with the key of `owner`.
pub(super) fn qualify(
    value: &mut Node,
    owner: &str,
    own: &Own<'_>,
    project: &LazyCell<GlobalEnums, impl FnOnce() -> GlobalEnums>,
) {
    if !own.is_empty() {
        rewrite(value, owner, own, project);
    }
}
