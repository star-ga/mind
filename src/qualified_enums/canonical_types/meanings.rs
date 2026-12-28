// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a bare type name means in a module: a struct, an enum or an alias, which the module
//! declares, imports, or gets from an import that passes it on (`pub import`).

use std::collections::BTreeSet;

use super::super::{Registry, canonical_module, current_module_path, last_part};
use crate::ast::{Module, Node, TypeAnn};
use crate::project::active_module_table::resolve_import;

/// The path of each import of `module` that `counts` takes, in the order of the file; `counts` is
/// asked whether the line is a `pub import`.
fn imports_that(module: &Module, counts: fn(bool) -> bool) -> Vec<String> {
    let owner = current_module_path();
    let mut imports = Vec::new();
    let mut pending: Vec<&Node> = module.items.iter().rev().collect();
    while let Some(item) = pending.pop() {
        match item {
            // `module name { use x ... }` is a transparent Block: its imports are the file's.
            Node::Block { stmts, .. } => pending.extend(stmts.iter().rev()),
            Node::Import { path, public, .. } if counts(*public) => imports
                .push(resolve_import(owner.as_deref(), path).unwrap_or_else(|| path.join("."))),
            _ => {}
        }
    }
    imports
}

pub(crate) fn module_imports(module: &Module) -> Vec<String> {
    imports_that(module, |_| true)
}

/// The imports that `module` gives on to each file that imports it.
pub(crate) fn passed_on(module: &Module) -> Vec<String> {
    imports_that(module, |public| public)
}

impl Registry {
    /// The source key of the type that the bare `name` is in module `scope`, outside of the
    /// functions that have a type parameter of that name. `use lib.Name` gives it too.
    pub(crate) fn meaning_of(&self, name: &str, scope: &str) -> Option<String> {
        let imports = self.imports_of(scope);
        let item = |import: &String| {
            let source = canonical_module(import);
            (last_part(import) == name && self.declared_types.contains(&source)).then_some(source)
        };
        let source = self.declared_source(name, Some(scope), imports);
        let source = source.or_else(|| self.imported_source(name, imports));
        let source = source.or_else(|| imports.iter().find_map(item));
        source.or_else(|| self.passed_source(name, imports, &item))
    }

    /// The one type `name` that a module of `imports`, which declares none itself, passes on from
    /// the modules of its `pub import` lines, however far.
    fn passed_source(
        &self,
        name: &str,
        imports: &[String],
        item: &dyn Fn(&String) -> Option<String>,
    ) -> Option<String> {
        if self.passed_on.is_empty() {
            return None;
        }
        let (mut seen, mut found) = (BTreeSet::new(), BTreeSet::new());
        let mut pending: Vec<&String> = imports.iter().collect();
        while let Some(import) = pending.pop() {
            if !seen.insert(import) {
                continue;
            }
            let given = self.exported_types.given_by(import, name).cloned();
            match given.or_else(|| item(import)) {
                Some(source) => drop(found.insert(source)),
                None => pending.extend(
                    self.passed_on
                        .get(&canonical_module(import))
                        .into_iter()
                        .flatten(),
                ),
            }
        }
        found.pop_first().filter(|_| found.is_empty())
    }

    /// The type that the declared `source` stands for: itself, or the struct or the enum at the end
    /// of its chain of aliases. An alias of any other type stands for itself.
    pub(crate) fn behind_alias(&self, source: &str) -> String {
        let mut seen = BTreeSet::new();
        let mut current = source.to_string();
        while let Some(TypeAnn::Named(name)) = self.alias_written.get(&current) {
            let owner = current.rsplit_once('.').map_or("", |(owner, _)| owner);
            let next = self
                .meaning_of(name, owner)
                .filter(|_| seen.insert(current.clone()));
            let Some(next) = next else { break };
            current = next;
        }
        current
    }

    /// The source key of each enum and each alias of the program, none of std.
    pub(crate) fn enums_and_aliases(&self) -> impl Iterator<Item = &String> {
        let all = self.alias_written.keys().chain(self.type_keys.keys());
        all.filter(|key| !key.starts_with("std."))
    }

    /// Is `end` (see [`Self::behind_alias`]) an alias of a number?
    pub(crate) fn stands_for_number(&self, end: &str) -> bool {
        let number = crate::project::module_table::foreign_aliases::is_scalar;
        self.alias_targets.get(end).is_some_and(number)
    }

    /// The type that the enum or the alias `source` stands for: an alias of a number its number.
    pub(crate) fn enum_or_target(&self, source: &str) -> TypeAnn {
        let end = self.behind_alias(source);
        let target = self.alias_targets.get(&end).cloned();
        target.unwrap_or(TypeAnn::Named(end))
    }
}
