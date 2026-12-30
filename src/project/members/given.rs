// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The module whose function an import gives to a file.
//
// Rust today; the MIND replacement is the module table of the self-hosted checker.

use std::collections::BTreeSet;

use super::{Member, ModuleExports, ModuleTable, active, functions_given, modules};

/// The modules whose function `name` the import `path` gives to the module that is read: the
/// module of `path`, else those whose function it gives on. Only an import of the item
/// (`use side.name`) gives a function without `pub`.
pub(crate) fn given_by(path: &str, name: &str) -> BTreeSet<String> {
    let current = crate::qualified_enums::current_module_path();
    let asked = (name.to_string(), Member::Function);
    let private = |module: &ModuleExports| module.unshown.iter().any(|other| other == name);
    let own = |import: &str, item: bool| -> Option<BTreeSet<String>> {
        let found = active::with(|table| modules(table, current.as_deref(), import));
        let known = !found.is_empty();
        let has = |m: &ModuleExports| m.names.members.contains(&asked) && (item || !private(m));
        let found = found.iter().filter(|m| has(m));
        known.then(|| found.map(|m| m.module_path.clone()).collect())
    };
    let of_item = || {
        let (module, item) = path.rsplit_once('.')?;
        (item == name).then(|| own(module, true)).flatten()
    };
    let Some(mut given) = own(path, false).or_else(of_item) else {
        return BTreeSet::new();
    };
    if given.is_empty() {
        given = functions_given(path, name);
        given.retain(|module| active::with(|t| t.is_none_or(|t| !t.is_unshown(module, name))));
    }
    given
}

/// Has a module of the program a function `name`, with `pub` or without?
pub(crate) fn in_program(name: &str) -> bool {
    let asked = (name.to_string(), Member::Function);
    active::with(|table| {
        let mut all = table.into_iter().flat_map(|table| table.modules.iter());
        all.any(|(path, module)| !path.starts_with("std.") && module.names.defined.contains(&asked))
    })
}

/// The files of the program that declare the function `name` and leave it out of their export list.
pub(crate) fn unexported(table: &ModuleTable, name: &str) -> Vec<String> {
    let of = |(path, module): (&String, &ModuleExports)| {
        let left = module.unexported_fns.iter().any(|own| own == name);
        (left && !path.starts_with("std.")).then(|| path.clone())
    };
    table.modules.iter().filter_map(of).collect()
}
