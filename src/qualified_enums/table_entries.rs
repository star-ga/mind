// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The entries of one module in the table of constant types that its readers use.
//!
//! A written type, or the enum of a variant, stands under `path.name`. The type that a module
//! gives its own constant without one (an integer literal is `i64`, a new name of a constant has
//! the type of that one) stands under `path.name:`. No name holds a `:`, so only a lookup that
//! asks for it finds it: the integer pass, which types a value where it is read.

use std::collections::BTreeMap;

use crate::ast::{Module, Node, TypeAnn};
use crate::eval::int_types::const_sign::Variants;
use crate::eval::int_types::{decls::constant_types, numbers, variant_type};
use crate::eval::type_aliases::LocalTypeAliases;

type Declared<'a> = (&'a String, &'a Option<TypeAnn>, &'a Node);

fn constants<'a>(items: &'a [Node], out: &mut Vec<Declared<'a>>) {
    for item in items {
        match item {
            Node::Const {
                name, ty, value, ..
            } => out.push((name, ty, value)),
            Node::Block { stmts, .. } => constants(stmts, out),
            _ => {}
        }
    }
}

/// The entries of `module`, whose path is `path` and whose aliases are `aliases`.
pub(super) fn of(
    path: &str,
    module: &Module,
    aliases: &LocalTypeAliases,
) -> BTreeMap<String, TypeAnn> {
    let _aliases = aliases.install();
    let mut all = Vec::new();
    constants(&module.items, &mut all);
    let variants = Variants::of(&numbers(module));
    let known = all.iter().copied().chain(variants.constants());
    let own = constant_types(known, &|_, name| name.to_string(), &|_| None);
    let mut found = BTreeMap::new();
    for (name, ty, value) in all {
        if let Some(ty) = ty.clone().or_else(|| variant_type(value)) {
            found.insert(format!("{path}.{name}"), ty);
        } else if let Some(Some(ty)) = own.get(name) {
            found.insert(format!("{path}.{name}:"), ty.clone());
        }
    }
    found
}
