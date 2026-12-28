// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record literal `T { .. }` in a file with several imports that give a `T`.
//!
//! The names of its fields say which one it makes, so it is read as `module.T { .. }` is. Where
//! they fit none, or two with another layout, the bare name stays, and `E2002` refuses it where
//! two are `pub`.

use crate::ast::{Module, Node};
use crate::eval::closures::node_children_mut;
use crate::ir::GlobalEnums;
use crate::type_checker::nerve_walk::any;

/// `module` with the owner written on each such literal; `None` without one.
pub(super) fn write(module: &Module) -> Option<Module> {
    crate::ir::with_global_enums(|g| {
        if !g.qualified.gives_a_name_twice() {
            return None;
        }
        let imports = crate::qualified_enums::module_imports(module);
        let current = crate::qualified_enums::current_module_path();
        let owner = |node: &Node| owner_of(g, node, (&imports, current.as_deref()));
        let is_owned = |node: &Node| owner(node).is_some();
        if !module.items.iter().any(|item| any(item, &is_owned)) {
            return None;
        }
        let mut out = module.clone();
        out.items.iter_mut().for_each(|item| name(item, &owner));
        Some(out)
    })
}

fn owner_of(g: &GlobalEnums, node: &Node, scope: (&[String], Option<&str>)) -> Option<String> {
    let Node::StructLit { name, fields, .. } = node else {
        return None;
    };
    if name.contains(['.', ':']) {
        return None;
    }
    let fields: Vec<&str> = fields.iter().map(|field| field.name.as_str()).collect();
    let literal = (name.as_str(), fields.as_slice());
    g.qualified
        .literal_owner(literal, scope, &g.qualified_structs)
}

fn name(node: &mut Node, owner: &dyn Fn(&Node) -> Option<String>) {
    if let Some(of) = owner(node) {
        if let Node::StructLit { name, .. } = node {
            *name = of;
        }
    }
    if let Node::FnDef(def, _) = node {
        def.body.iter_mut().for_each(|stmt| name(stmt, owner));
    }
    for child in node_children_mut(node) {
        name(child, owner);
    }
}
