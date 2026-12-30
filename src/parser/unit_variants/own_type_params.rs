// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A type parameter with the name of a type alias of its file, or of one that it imports.
//!
//! `type R = u8` beside `fn id<R>(x: R) -> R`: inside of the function `R` is its own parameter.
//! The passes that read an alias by its name do not know the function, so the parameter gets a
//! name here that no alias has.

use std::collections::BTreeSet;

use super::{alias_heads::imports_alias, walk};
use crate::ast::{FnDefData, Node, Span, TypeAnn};
use crate::eval::lower::generic_instance::substitute;
use crate::eval::type_names::each_type;
use crate::parser::P;

/// Give each type parameter that an alias of the file or of an import hides a name of its own.
pub(super) fn apply(items: &mut [Node], p: &P<'_>) {
    let mut aliases = BTreeSet::new();
    collect(items, &mut aliases);
    let imports = imports_alias(p);
    if imports || !aliases.is_empty() {
        let is_alias =
            |name: &str| aliases.contains(name) || imports && p.enum_scope.is_alias(name);
        // The function inside of a function comes first: its own parameter is another one.
        for item in items {
            walk(item, &mut |node| rename(node, &is_alias));
        }
    }
}

fn collect(items: &[Node], aliases: &mut BTreeSet<String>) {
    for item in items {
        match item {
            Node::TypeAlias { name, .. } => {
                aliases.insert(name.clone());
            }
            Node::Block { stmts, .. } => collect(stmts, aliases),
            _ => {}
        }
    }
}

/// `function` with a name of its own for each type parameter that `is_type` knows as a type, in the
/// signature and in the body; `None` when it has no such parameter.
pub(crate) fn renamed(function: &FnDefData, is_type: &dyn Fn(&str) -> bool) -> Option<FnDefData> {
    if !function.type_params.iter().any(|param| is_type(param)) {
        return None;
    }
    let mut node = Node::FnDef(Box::new(function.clone()), Span::new(0, 0));
    rename(&mut node, is_type);
    match node {
        Node::FnDef(function, _) => Some(*function),
        _ => None,
    }
}

fn rename(node: &mut Node, is_alias: &dyn Fn(&str) -> bool) {
    let Node::FnDef(function, _) = &mut *node else {
        return;
    };
    let own = |name: &str| format!("{name}__type_parameter");
    let mut hidden = Vec::new();
    for param in &mut function.type_params {
        if is_alias(param) {
            hidden.push(std::mem::replace(param, own(param)));
        }
    }
    if hidden.is_empty() {
        return;
    }
    let of = |name: &str| {
        let is_param = hidden.iter().any(|param| param == name);
        is_param.then(|| TypeAnn::Named(own(name)))
    };
    let at = |ty: &TypeAnn| substitute(ty, &of);
    each_type(node, &at);
    walk(node, &mut |inner| {
        if let Node::Closure(closure, _) = inner {
            closure.params.iter_mut().for_each(|p| p.ty = at(&p.ty));
            closure.ret_type.iter_mut().for_each(|ty| *ty = at(ty));
            closure
                .body
                .iter_mut()
                .for_each(|stmt| each_type(stmt, &at));
        }
    });
}
