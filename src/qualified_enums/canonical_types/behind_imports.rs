// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A type of the program with the name of one of std that reaches a file through another file.
//!
//! `b` declares `struct String`, `a` imports `b` and gives such a value, `main` imports `a` alone.
//! In `main` the value has the bare type name `String`. The build and the evaluator took it for the
//! string of std, and `s.len()` read a word of the record in place of the `string_len` of `b`.
//
// shortcut: where a file on the way also imports a module of std that gives such a value, the bare
// name does not say which one is meant, and std answers; upgrade when a type carries its owner.

use std::collections::BTreeSet;

use super::super::{Registry, canonical_module};
use crate::ast::{Node, TypeAnn};
use crate::project::stdlib::bundled_module_ast;

/// Does a module that `file` reaches by its imports, however far, declare a struct or an enum
/// `name`, while no file on the way imports a module of std that gives a value of that name?
pub(crate) fn declared_behind(file: &str, name: &str) -> bool {
    crate::ir::with_global_enums(|global| global.qualified.declared_behind(file, name))
}

/// The path of a module or an item of std.
fn std_path(path: &str) -> Option<&str> {
    let path = path.strip_prefix("crate.").unwrap_or(path);
    path.starts_with("std.").then_some(path)
}

/// Gives the module of std that `path` names, or whose item it names, a value of the type `name`:
/// the result of a `pub` function or a field of a struct?
fn std_gives(path: &str, name: &str) -> bool {
    let parent = path.rsplit_once('.').map(|(parent, _)| parent);
    let Some(module) = bundled_module_ast(path).or_else(|| bundled_module_ast(parent?)) else {
        return false;
    };
    let named = |ty: &TypeAnn| matches!(ty, TypeAnn::Named(given) if given == name);
    module.items.iter().any(|item| match item {
        Node::FnDef(fd, _) => fd.is_pub && fd.ret_type.as_ref().is_some_and(named),
        Node::StructDef { fields, .. } => fields.iter().any(|field| named(&field.ty)),
        _ => false,
    })
}

impl Registry {
    /// Can the program hold a value of the struct `key` of std: does a file of it import the module
    /// of the struct, or one that gives such a value?
    pub(crate) fn reaches_std(&self, key: &str) -> bool {
        let Some((owner, name)) = key.rsplit_once('.') else {
            return false;
        };
        let files = self.module_imports.iter();
        let own = files.filter(|(file, _)| std_path(file).is_none());
        let mut imports = own
            .flat_map(|(_, imports)| imports)
            .map(|i| canonical_module(i));
        imports.any(|import| {
            std_path(&import).is_some_and(|path| {
                let below = path.strip_prefix(owner);
                below.is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
                    || std_gives(path, name)
            })
        })
    }

    fn declared_behind(&self, file: &str, name: &str) -> bool {
        let types = self.declared_types.iter();
        let owners: BTreeSet<&str> = types
            .filter(|key| !self.alias_written.contains_key(*key))
            .filter_map(|key| key.strip_suffix(name)?.strip_suffix('.'))
            .filter(|module| std_path(module).is_none())
            .collect();
        // Most programs declare no such type: then no import is followed.
        if owners.is_empty() {
            return false;
        }
        let (mut seen, mut found) = (BTreeSet::new(), false);
        let mut open = vec![canonical_module(file)];
        while let Some(path) = open.pop() {
            if let Some(path) = std_path(&path) {
                if std_gives(path, name) {
                    return false;
                }
                continue;
            }
            // `use m.f` names one item of the module `m`; `crate` is no parent of a module.
            let parent = path.rsplit_once('.').map(|(parent, _)| parent);
            let parent = parent.filter(|parent| *parent != "crate");
            let mut names = [Some(path.as_str()), parent].into_iter().flatten();
            let module = names.find_map(|name| self.module_imports.get_key_value(name));
            let Some((module, imports)) = module.filter(|(module, _)| seen.insert(*module)) else {
                continue;
            };
            found |= owners.contains(module.as_str());
            open.extend(imports.iter().map(|import| canonical_module(import)));
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::std_gives;

    #[test]
    fn a_module_of_std_gives_the_types_of_its_functions_and_fields() {
        for (path, name) in [
            ("std.string", "String"),
            ("std.string.String", "String"),
            ("std.io", "String"),
            ("std.bignum", "Vec"),
            ("std.map", "Map"),
        ] {
            assert!(std_gives(path, name), "{path} gives a {name}");
        }
        for (path, name) in [("std.vec", "String"), ("std.no_such", "String")] {
            assert!(!std_gives(path, name), "{path} gives no {name}");
        }
    }
}
