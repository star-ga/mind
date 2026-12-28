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
    let asked = (name.to_string(), Member::Function);
    let mut out = BTreeMap::new();
    for import in &table.get(owner)?.names.imports {
        let mut targets = modules(Some(table), Some(owner), import);
        let item = import.rsplit_once('.').filter(|_| targets.is_empty());
        if let Some((module, _)) = item.filter(|(_, last)| *last == name) {
            targets = modules(Some(table), Some(owner), module);
        }
        let targets: Vec<_> = targets.into_iter().map(|m| m.module_path).collect();
        for module in &targets {
            *out.entry(module.clone()).or_default() |= item.is_some();
        }
        for module in given_on(Some(table), targets, &asked) {
            out.entry(module).or_default();
        }
    }
    Some(out)
}
