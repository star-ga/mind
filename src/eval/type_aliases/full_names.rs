// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The full names of aliases: `crate.T` for `type T = u8` of the file `crate`.
//!
//! What another file writes is read here by its bare name: the type parameter `T` of a function, or
//! the enum `T` of a field. An alias `T` of this file would give it the meaning of this file. So
//! where another file has such a name, the alias gets its full name in each place that this file
//! writes, and `T` alone means what it means in a file without the alias.

use std::collections::BTreeMap;

use super::{ACTIVE_ALIASES, LocalTypeAliases};
use crate::ast::{Node, TypeAnn};
use crate::project::module_table::foreign_aliases::is_scalar;
use crate::qualified_enums::{current_module_path, is_far_type};

/// The aliases of the file for a number, a `bool` or a text whose name another file has for a type
/// or a type parameter, each with its full name. An alias for another type can stand before `.` and
/// `::`, where no type is written: it keeps its name.
pub(crate) fn of(items: &[Node]) -> Option<LocalTypeAliases> {
    if !has_alias(items) {
        return None;
    }
    let mut aliases = BTreeMap::new();
    collect(items, &LocalTypeAliases::new(items), &mut aliases);
    // No name of the language has another meaning by these.
    let own_usize = true;
    (!aliases.is_empty()).then(|| LocalTypeAliases {
        aliases,
        own_usize,
        ..LocalTypeAliases::default()
    })
}

fn has_alias(items: &[Node]) -> bool {
    items.iter().any(|item| match item {
        Node::TypeAlias { .. } => true,
        Node::Block { stmts, .. } => has_alias(stmts),
        _ => false,
    })
}

fn collect(items: &[Node], all: &LocalTypeAliases, found: &mut BTreeMap<String, TypeAnn>) {
    for item in items {
        match item {
            Node::TypeAlias { name, target, .. } => {
                if is_far_type(name) && is_scalar(&all.resolve_with_imports(target)) {
                    let here = current_module_path();
                    let full = format!("{}.{name}", here.as_deref().unwrap_or("crate"));
                    found.insert(name.clone(), TypeAnn::Named(full));
                }
            }
            Node::Block { stmts, .. } => collect(stmts, all, found),
            _ => {}
        }
    }
}

/// Give the aliases `far` of `items` their full names, there and in the targets of the other ones.
pub(crate) fn write(items: &mut [Node], far: &LocalTypeAliases) {
    for item in items {
        match item {
            Node::TypeAlias { name, target, .. } => {
                *target = far.resolve(target);
                if let TypeAnn::Named(full) = far.resolve(&TypeAnn::Named(name.clone())) {
                    *name = full;
                }
            }
            Node::Block { stmts, .. } => write(stmts, far),
            _ => {}
        }
    }
}

/// Has the file that is read now an alias with the full name `key`? Then its last word alone is a
/// name of another file.
pub(crate) fn has(key: &str) -> bool {
    ACTIVE_ALIASES.with(|active| active.borrow().aliases.contains_key(key))
}
