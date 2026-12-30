// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the imports of a file give it under a bare name.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::collections::BTreeMap;

use super::{ModuleTable, given_on, modules};
use crate::type_checker::qualified_imports::Member;

/// The modules whose function `name` the written imports of the module `owner` can give it, with
/// `true` where one names the function (`use side.f`). One without `pub` is among them.
pub(crate) fn functions_imported(
    table: &ModuleTable,
    owner: &str,
    name: &str,
) -> Option<BTreeMap<String, bool>> {
    imported(table, owner, |_| true, name)
}

/// Does an import give the file `owner` a function `name` of a module of the program: one with `pub`
/// or one that the import names? A `word` before the name is the last part of the path; where it is
/// none, as in `use side as s`, each import counts.
pub(crate) fn imports_function(
    table: &ModuleTable,
    owner: &str,
    word: Option<&str>,
    name: &str,
) -> bool {
    let asked = (name.to_string(), Member::Function);
    let of_word = |import: &str| import.rsplit('.').next() == word;
    let mut paths = table.get(owner).into_iter().flat_map(|m| &m.names.imports);
    let any = word.is_none() || !paths.any(|import| of_word(import));
    let given = imported(table, owner, |import| any || of_word(import), name);
    given.into_iter().flatten().any(|(module, item)| {
        let has = table
            .get(&module)
            .is_some_and(|m| m.names.members.contains(&asked));
        has && !module.starts_with("std.") && (item || !table.is_unshown(&module, name))
    })
}

/// [`functions_imported`] of the imports that `counts` takes.
fn imported(
    table: &ModuleTable,
    owner: &str,
    counts: impl Fn(&str) -> bool,
    name: &str,
) -> Option<BTreeMap<String, bool>> {
    let asked = (name.to_string(), Member::Function);
    let mut out = BTreeMap::new();
    let imports = table.get(owner)?.names.imports.iter();
    for import in imports.filter(|import| counts(import)) {
        let mut targets = modules(Some(table), Some(owner), import);
        let item = import.rsplit_once('.').filter(|_| targets.is_empty());
        if let Some((module, _)) = item.filter(|(_, last)| *last == name) {
            targets = modules(Some(table), Some(owner), module);
        }
        let targets: Vec<_> = targets.iter().map(|m| m.module_path.clone()).collect();
        for module in &targets {
            *out.entry(module.clone()).or_default() |= item.is_some();
        }
        for module in given_on(Some(table), targets, &asked) {
            out.entry(module).or_default();
        }
    }
    Some(out)
}
