// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that a module sees: all of them, or the one of a name. A pass that walks each module
//! of a program asks for the few names that a module calls: the whole table for each module grows
//! with the square of the program.

use std::collections::BTreeMap;

use super::bare_select::{declared_in_c, drop_private, select};
use super::{
    ACTIVE, ACTIVE_RESOLVED_IMPORTS, bare_module_visible, captured_import_targets_from_map,
    captured_targets, local_extern_hides,
};
use crate::project::module_table::{ExportedFn, ModuleTable};

type Owned = (String, ExportedFn);

/// Return all typed function signatures visible to the current module, each with its owner. This
/// applies the same owner selection as [`lookup_visible_fn`], omitting
/// ambiguous names so lowering cannot register an arbitrary ABI. A std function that no
/// imported module hides is kept with its types, also without its import (`bare_select`).
pub(crate) fn visible_fns(owner: Option<&str>) -> Vec<Owned> {
    ACTIVE_RESOLVED_IMPORTS.with(|resolved| {
        let captured = captured_import_targets_from_map(resolved.borrow().as_ref(), owner);
        ACTIVE.with(|active| {
            let table = active.borrow();
            let Some(table) = table.as_ref() else {
                return Vec::new();
            };
            let mut by_name: BTreeMap<&str, Vec<(&str, &ExportedFn)>> = BTreeMap::new();
            for (module, function) in table.all_exported_fn_refs() {
                if local_extern_hides(&function.name) {
                    continue;
                }
                by_name
                    .entry(&function.name)
                    .or_default()
                    .push((module, function));
            }
            for (name, candidates) in by_name.iter_mut() {
                let imports = resolved.borrow();
                drop_private(table, owner, name, imports.as_ref(), candidates);
            }
            let in_c = declared_in_c(owner, &captured, table);
            by_name
                .into_values()
                .filter_map(|found| select(&found, owner, &captured, &in_c))
                .collect()
        })
    })
}

/// The function that the bare `name` means in the module `owner`, with the module that has it: the
/// entry of [`visible_fns`].
pub(crate) fn visible_fn(owner: Option<&str>, name: &str) -> Option<Owned> {
    if local_extern_hides(name) {
        return None;
    }
    with_table(|table| {
        let mut candidates = table.exported_fn_refs_of(name);
        if candidates.is_empty() {
            return None;
        }
        ACTIVE_RESOLVED_IMPORTS.with_borrow(|resolved| {
            let captured = &*captured_targets(resolved.as_ref(), owner);
            drop_private(table, owner, name, resolved.as_ref(), &mut candidates);
            // Only a function of std yields to a C declaration.
            let of_std = candidates.iter().any(|(m, _)| m.starts_with("std."));
            let visible = |module: &str| bare_module_visible(module, owner, captured);
            let in_c = of_std && table.declares_extern(name, visible);
            let in_c = in_c.then_some(name).into_iter().collect();
            select(&candidates, owner, captured, &in_c)
        })
    })
}

/// The function `name` of the module `lib` itself, when that is what the bare name means there.
pub(crate) fn given_fn(lib: &str, name: &str) -> Option<Owned> {
    let has = |table: &ModuleTable| {
        let all = table.exported_fn_candidate_refs(name);
        all.iter().any(|(module, _)| *module == lib).then_some(())
    };
    with_table(has)?;
    visible_fn(Some(lib), name).filter(|(owner, _)| owner == lib)
}

fn with_table<T>(ask: impl FnOnce(&ModuleTable) -> Option<T>) -> Option<T> {
    ACTIVE.with_borrow(|table| ask(table.as_ref()?))
}

#[cfg(test)]
#[path = "one_name_tests.rs"]
mod tests;
