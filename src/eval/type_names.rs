// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Type names read in the module that writes them.
//!
//! A bare type name has a meaning only in its own module: `type W = i64` in one file and
//! `type W = u64` in another, or a struct `A` that two modules declare with other field orders.
//! These walks replace such a name by what it means there, before the name leaves its module.

#[cfg(feature = "cross-module-imports")]
use std::{cell::RefCell, collections::BTreeSet};

use crate::ast::{Module, Node, TypeAnn};
use crate::eval::closures::node_children_mut;
#[cfg(feature = "cross-module-imports")]
use crate::eval::type_aliases::{beside_params, each_name, full_names};

/// The start of the names of a copy of a list for a fixed array (`int_types::places::fixed_copy`).
pub(crate) const FIXED_COPY: &str = "__mind_fixed_";

/// Replace each type written in `node` by `f` of it, and so the name of each struct literal.
pub(crate) fn each_type(node: &mut Node, f: &dyn Fn(&TypeAnn) -> TypeAnn) {
    if let Node::FnDef(fd, _) = node {
        // `T` of the function is no alias `T` of the file.
        let _open = super::open_params::enter(&fd.type_params);
        let one = |ty: &mut TypeAnn| *ty = f(ty);
        fd.params.iter_mut().for_each(|param| one(&mut param.ty));
        fd.ret_type.iter_mut().for_each(one);
        fd.body.iter_mut().for_each(|stmt| each_type(stmt, f));
    }
    own_types(node, f);
    for child in node_children_mut(node) {
        each_type(child, f);
    }
}

/// [`each_type`] for the types of `node` itself, which is no function.
pub(crate) fn own_types(node: &mut Node, f: &dyn Fn(&TypeAnn) -> TypeAnn) {
    let one = |ty: &mut TypeAnn| *ty = f(ty);
    match node {
        Node::Let { ann: Some(ty), .. }
        | Node::Const { ty: Some(ty), .. }
        | Node::ExternConst { ty, .. }
        | Node::As { ty, .. } => one(ty),
        Node::StructLit { name, .. } => {
            if let TypeAnn::Named(new) = f(&TypeAnn::Named(name.clone())) {
                *name = new;
            }
        }
        Node::StructDef { fields, .. } => fields.iter_mut().for_each(|field| one(&mut field.ty)),
        Node::EnumDef { variants, .. } => {
            let payloads = variants.iter_mut().flat_map(|v| v.payload.iter_mut());
            payloads.for_each(one);
        }
        Node::Closure(closure, _) => {
            closure.params.iter_mut().for_each(|p| one(&mut p.ty));
            closure.ret_type.iter_mut().for_each(one);
        }
        _ => {}
    }
}

/// The names of `names` that `items` write as a type outside of the functions that have a type
/// parameter of that name.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn written_types(items: &[Node], names: &BTreeSet<String>) -> BTreeSet<String> {
    let found = RefCell::new(BTreeSet::new());
    let note = |ty: &TypeAnn, params: &[String]| {
        each_name(ty.clone(), &|name| {
            if names.contains(name) && !params.iter().any(|param| param == name) {
                found.borrow_mut().insert(name.to_string());
            }
            None
        })
    };
    let mut pending: Vec<&Node> = items.iter().collect();
    while let Some(item) = pending.pop() {
        match item {
            Node::Block { stmts, .. } => pending.extend(stmts),
            Node::ImplBlock { methods, .. } => pending.extend(methods),
            Node::TypeAlias { target, .. } => drop(note(target, &[])),
            Node::FnDef(def, _) => each_type(&mut item.clone(), &|ty| note(ty, &def.type_params)),
            _ => each_type(&mut item.clone(), &|ty| note(ty, &[])),
        }
    }
    found.into_inner()
}

/// Replace the aliases of `module` by their targets, so its items keep their types in a module
/// that merges several files.
pub(crate) fn resolve_aliases(module: &mut Module) {
    let has_alias = |item: &Node| matches!(item, Node::TypeAlias { .. } | Node::Import { .. });
    if !module.items.iter().any(has_alias) {
        return;
    }
    let _aliases = super::type_aliases::LocalTypeAliases::new(&module.items).install();
    for item in &mut module.items {
        each_type(item, &|ty| super::type_aliases::resolve_active(ty));
    }
    #[cfg(feature = "cross-module-imports")]
    if let Some(far) = full_names::of(&module.items) {
        full_names::write(&mut module.items, &far);
    }
}

/// `module` with the owner written on each struct name that several modules declare and that this
/// one imports, and on each alias of [`full_names::of`]; `None` when it has no such name.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn own_names(module: &Module) -> Option<Module> {
    let written = full_names::of(&module.items).map(|far| {
        let mut out = module.clone();
        // `T` of a function is no alias `T` of the file.
        let write =
            |ty: &TypeAnn| beside_params(ty, &super::open_params::is_open, &|ty| far.resolve(ty));
        out.items
            .iter_mut()
            .for_each(|item| each_type(item, &write));
        full_names::write(&mut out.items, &far);
        out
    });
    own_structs(written.as_ref().unwrap_or(module)).or(written)
}

#[cfg(feature = "cross-module-imports")]
fn own_structs(module: &Module) -> Option<Module> {
    let path = crate::qualified_enums::current_module_path()?;
    crate::ir::with_global_enums(|g| {
        if g.owned_layouts.is_empty() {
            return None;
        }
        let imports = g.qualified.module_imports.get(&path)?;
        // `T` of the function is no record `T` of the program.
        let own = |ty: &TypeAnn| {
            beside_params(ty, &super::open_params::is_open, &|ty| {
                crate::project::std_struct_schema::own_type(&g.owned_layouts, &path, imports, ty)
            })
        };
        let mut out = module.clone();
        for item in &mut out.items {
            each_type(item, &own);
        }
        Some(out)
    })
}
