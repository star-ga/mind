// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The methods that an `impl` in another file of the program gives to a text, a list or a map
//! under the name of a function of std. A build links such a method by its name, whichever file
//! has it, so a call in this file means it before the function of std.

use std::collections::BTreeSet;

use super::Callees;
use crate::ast::TypeAnn;
use crate::eval::string_record::std_method;
use crate::project::active_module_table;
use crate::project::link_names::runtime_call;
use crate::qualified_enums::{canonical_module, current_module_path, declaring_module};

/// One such method: its name, the type that its `impl` names, its module and its declared types.
struct FarImpl {
    name: &'static str,
    of: String,
    module: String,
    params: Vec<TypeAnn>,
    ret: Option<TypeAnn>,
}

fn of_std(module: &str) -> bool {
    module.trim_start_matches("crate.").starts_with("std.")
}

/// Does `module`, or a file of the program that it imports, declare the type `of` that its `impl`
/// names? Then the `impl` is for that type.
fn has_own_type(module: &str, of: &str) -> bool {
    let module = canonical_module(module);
    let imports = crate::ir::with_global_enums(|g| {
        let found = g.qualified.module_imports.get(&module).cloned();
        found.unwrap_or_default()
    });
    let mut files = std::iter::once(&module).chain(&imports);
    files.any(|file| {
        let file = canonical_module(file);
        !of_std(&file) && declaring_module(&format!("{file}.{of}")).is_some()
    })
}

/// The methods that the open file can mean. Two files that give one name are no answer, as their
/// build does not link. The files of std mean std.
fn found() -> Vec<FarImpl> {
    let Some(current) = current_module_path().filter(|current| !of_std(current)) else {
        return Vec::new();
    };
    let one = |name: &'static str| {
        let mut all: Vec<FarImpl> = active_module_table::with(|table| {
            let Some(table) = table else {
                return Vec::new();
            };
            let of_impl = |module: &str| table.get(module)?.fn_params.get(name)?.1.clone();
            let all = table.exported_fn_candidate_refs(name).into_iter();
            let all = all.filter(|(module, function)| {
                *module != current && !of_std(module) && function.type_params.is_empty()
            });
            let far = all.filter_map(|(module, function)| {
                Some(FarImpl {
                    name,
                    of: of_impl(module)?,
                    module: module.to_string(),
                    params: function.param_types.clone(),
                    ret: function.ret_type.clone(),
                })
            });
            far.collect()
        });
        let only = all.pop().filter(|_| all.is_empty())?;
        (!has_own_type(&only.module, &only.of)).then_some(only)
    };
    std_method::names_of_methods().filter_map(one).collect()
}

/// The names of those methods.
pub(super) fn names() -> BTreeSet<String> {
    let found = found().into_iter();
    found.map(|far| far.name.to_string()).collect()
}

impl Callees {
    /// Take those methods into the table. The signature stands under the name only where the
    /// build gives the function of std another symbol.
    pub(super) fn add_far_impls(&mut self) {
        for far in found() {
            let own = self.functions.get(far.name);
            if own.is_some_and(|own| own.local) {
                continue;
            }
            self.impls.insert(far.name.to_string());
            if runtime_call(far.name.to_string()) != far.name {
                let callee = self.imported(Some(far.module), far.params, far.ret);
                self.functions.insert(far.name.to_string(), callee);
            }
        }
    }
}
