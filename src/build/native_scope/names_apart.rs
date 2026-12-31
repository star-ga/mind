// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The native image has one function for a name of the program, and each call of the name in the
//! program takes it. So a file that calls a function of std or of the compiler with that name would
//! run the function of another file: such a program is refused, and the place to change is named.
//! Which function a call means is the answer of the type check (`lookup_visible_fn_owned`). An MLIR
//! build holds the files that no file imports too, and an image does not: it would run the built-in
//! where that build runs a function of such a file (`program_names::outside`).

use std::collections::{BTreeMap, BTreeSet};

use super::{NativeSource, ScopeRefusal, captured_text, refuse};
use crate::ast::{Module, Node};
use crate::project::active_module_table::{self as table, FileScopeGuard, lookup_visible_fn_owned};
use crate::project::link_names::FileScope;
use crate::project::module_table::ModuleTable;
use crate::project::program_names::{called, outside, outside_words};
use crate::qualified_enums::ModuleGuard;
use crate::type_checker::nerve_walk::walk;
use crate::type_checker::resolve::BARE_BUILTINS;

/// The functions of `module`, with their `pub`.
fn functions(module: &Module) -> BTreeMap<String, bool> {
    let mut own = BTreeMap::new();
    for item in &module.items {
        walk(item, &mut |node| {
            if let Node::FnDef(f, _) = node {
                own.insert(f.name.clone(), f.is_pub);
            }
        });
    }
    own
}

/// Under the installed scope of the project: `sources` are its linked files.
pub(super) fn check(sources: &[NativeSource]) -> Result<(), ScopeRefusal> {
    let one_file = || table::with(|t| t.is_none_or(ModuleTable::stands_alone));
    if sources.len() < 2 && one_file() {
        return Ok(());
    }
    let linked = sources.iter().map(|source| source.module_path.as_str());
    let linked: BTreeSet<&str> = linked.collect();
    let mut all = Vec::new();
    for source in sources {
        if let Ok(module) = crate::parser::parse(captured_text(&source.source, source)?) {
            all.push((source.module_path.as_str(), functions(&module), module));
        }
    }
    for (caller, own, module) in &all {
        let _owner = ModuleGuard::install(caller.to_string());
        let _file = FileScopeGuard::install(module);
        let _calls = FileScope::install(module);
        for name in called(module) {
            let apart = outside(caller, name).filter(|_| !own.contains_key(name));
            if let Some(owner) = apart.filter(|owner| !linked.contains(owner.as_str())) {
                let text = outside_words(caller, name, &owner, "the native image");
                return refuse("scope.private_function_name", text);
            }
            let mut others = all.iter().filter(|(_, of, _)| of.contains_key(name));
            let Some((owner, of, _)) = others.next().filter(|_| !own.contains_key(name)) else {
                continue;
            };
            let meant = lookup_visible_fn_owned(Some(caller), name).and_then(|(owner, _)| owner);
            if meant.is_some_and(|meant| all.iter().any(|(path, ..)| *path == meant)) {
                continue;
            }
            let of_whom = match BARE_BUILTINS.contains(&name) {
                true => "of the language",
                false => "of std",
            };
            let kept = match of[name] {
                true => "that it does not import",
                false => "without `pub`",
            };
            return refuse(
                "scope.private_function_name",
                format!(
                    "module `{caller}` calls `{name}` {of_whom}, and module `{owner}` has a \
                     function `{name}` {kept}: the native image has one function for a \
                     name, so give the function of `{owner}` another name"
                ),
            );
        }
    }
    Ok(())
}
