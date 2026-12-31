// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A signature that names a type alias of another module (`types.Hash`) is read with the scalar
//! type that the alias stands for: the caller of the function may not import that module, and
//! the name alone lowers as `i64`. A type parameter `T` in it is no type `T` of another file.

use std::collections::{BTreeMap, BTreeSet};

use super::ModuleTable;
use crate::ast::{Module, Node, TypeAnn};
use crate::eval::string_equality::opened;
use crate::eval::type_aliases::LocalTypeAliases;

/// The type names that one module declares, and the modules that it imports.
#[derive(Default)]
struct Scope {
    aliases: BTreeMap<String, TypeAnn>,
    /// Its structs and enums: they hide an imported alias of the same name.
    records: BTreeSet<String>,
    imports: BTreeSet<String>,
}

type Scopes = BTreeMap<String, Scope>;

/// Read each exported signature of `table` through the aliases of the modules of `parsed`.
pub(super) fn resolve(table: &mut ModuleTable, parsed: &[(String, &Module)]) {
    let mut scopes = Scopes::new();
    for (path, module) in parsed {
        let mut scope = Scope::default();
        let local = LocalTypeAliases::new(&module.items);
        collect(table, &module.items, &local, &mut scope);
        scopes.insert(path.clone(), scope);
    }
    for module in table.modules.values_mut() {
        let at = module.module_path.as_str();
        for function in &mut module.exported_fns {
            let own = &function.type_params;
            let params = function.param_types.iter_mut();
            for ty in params.chain(function.ret_type.as_mut()) {
                rewrite(&scopes, at, own, ty);
            }
            let is_type = |name: &&String| {
                let mut files = scopes.values();
                files.any(|file| file.aliases.contains_key(*name) || file.records.contains(*name))
            };
            // `T` of the function, read in another file, is no alias, record or enum `T` that this
            // one sees: it gets a name that no type has. The parser does so beside an own alias.
            let hidden: Vec<String> = own.iter().filter(is_type).cloned().collect();
            if !hidden.is_empty() {
                let params = function.param_types.iter_mut();
                for ty in params.chain(function.ret_type.as_mut()) {
                    *ty = opened(ty, &hidden);
                }
            }
        }
    }
}

/// Do `items` declare a struct or an enum `of`?
pub(super) fn declares_type(items: &[&Node], of: &str) -> bool {
    items.iter().any(|item| match item {
        Node::StructDef { name, .. } | Node::EnumDef { name, .. } => name == of,
        _ => false,
    })
}

fn collect(table: &ModuleTable, items: &[Node], local: &LocalTypeAliases, scope: &mut Scope) {
    for item in items {
        match item {
            Node::TypeAlias { name, target, .. } => {
                scope.aliases.insert(name.clone(), local.resolve(target));
            }
            Node::StructDef { name, .. } | Node::EnumDef { name, .. } => {
                scope.records.insert(name.clone());
            }
            Node::Import { path, .. } => {
                // `use types.Hash` names the module of the item.
                let parent = &path[..path.len().saturating_sub(1)];
                let found = table.get_import(path).or_else(|| table.get_import(parent));
                scope
                    .imports
                    .extend(found.map(|module| module.module_path.clone()));
            }
            Node::Block { stmts, .. } => collect(table, stmts, local, scope),
            _ => {}
        }
    }
}

fn rewrite(scopes: &Scopes, at: &str, type_params: &[String], ty: &mut TypeAnn) {
    match ty {
        TypeAnn::Named(name) if !type_params.contains(name) => {
            // The bound ends a cycle of aliases across modules.
            if let Some(found) = target(scopes, at, name, scopes.len()) {
                *ty = found;
            }
        }
        TypeAnn::Slice { element, .. } | TypeAnn::Array { element, .. } => {
            rewrite(scopes, at, type_params, element);
        }
        TypeAnn::Ref { target, .. } => rewrite(scopes, at, type_params, target),
        _ => {}
    }
}

/// The scalar type that `name`, written in module `at`, stands for through an alias. `None` when
/// it is no alias, when two modules give it, or when it stands for a type that is no scalar.
fn target(scopes: &Scopes, at: &str, name: &str, hops: usize) -> Option<TypeAnn> {
    let scope = scopes.get(at)?;
    let (owner, alias) = match name.rsplit_once('.') {
        Some((word, base)) => {
            let dotted = format!(".{word}");
            let named = scope.imports.iter();
            let named = named.filter(|m| *m == word || m.ends_with(&dotted));
            only(scopes, named, base)?
        }
        None => match scope.aliases.get(name) {
            Some(alias) => (at, alias),
            None if scope.records.contains(name) => return None,
            None => only(scopes, scope.imports.iter(), name)?,
        },
    };
    match alias {
        ty if is_scalar(ty) => Some(ty.clone()),
        TypeAnn::Named(next) if hops > 0 => target(scopes, owner, next, hops - 1),
        _ => None,
    }
}

/// The one module of `modules` that declares the alias `name`, with its target.
fn only<'a>(
    scopes: &'a Scopes,
    modules: impl Iterator<Item = &'a String>,
    name: &str,
) -> Option<(&'a str, &'a TypeAnn)> {
    let mut found = modules.filter_map(|module| {
        let alias = scopes.get(module)?.aliases.get(name)?;
        Some((module.as_str(), alias))
    });
    let first = found.next()?;
    found.next().is_none().then_some(first)
}

/// A number, a `bool` or a text: a type that means the same in every module.
pub(crate) fn is_scalar(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32
        | TypeAnn::ScalarI64
        | TypeAnn::ScalarU32
        | TypeAnn::ScalarF32
        | TypeAnn::ScalarF64
        | TypeAnn::ScalarBool => true,
        TypeAnn::Named(name) => {
            ["i8", "i16", "u8", "u16", "u64", "String"].contains(&name.as_str())
        }
        _ => false,
    }
}
