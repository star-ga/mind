// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function whose ways all end in a store, or in a call of such a function, has no number,
//! over any chain of files. The files are read one time; the calls are closed here, once.

use std::collections::{BTreeMap, BTreeSet};

use super::{UNREAD_END, UNREAD_SOME};
use crate::ast::{Module, Node};
use crate::eval::lower::seen_store;
use crate::eval::type_aliases::LocalTypeAliases;
use crate::project::module_table::ModuleTable;
use crate::type_checker::lowering_refusals::COLLECTION_MUTATORS;
use crate::type_checker::nerve_walk;

/// A function of a module.
type Function = (String, String);

/// Give each function of `table` that ends so on each way the part `!`, and one that does on
/// some way only the part `?`, to a fixed point.
pub(in crate::project::module_table) fn close(
    table: &mut ModuleTable,
    parsed: &[(String, &Module)],
) {
    let methods = project_methods(table);
    let mut decls = seen_store::Decls::default();
    let own_files = || parsed.iter().filter(|(path, _)| !path.starts_with("std."));
    own_files().for_each(|(_, ast)| decls.add(ast));
    let mut marked = BTreeSet::new();
    let mut some = BTreeSet::new();
    let mut ways: BTreeMap<Function, seen_store::Ends> = BTreeMap::new();
    let store = |method: &str| !methods.contains(method);
    let mut waiting: BTreeMap<Function, Vec<Function>> = BTreeMap::new();
    // One entry for each call that ends a function: the function and whom the name may mean.
    let mut calls: Vec<(Function, Vec<Function>)> = Vec::new();
    for (path, ast) in own_files() {
        let Some(module) = table.get(path) else {
            continue;
        };
        // A store into a seen collection has no number. A receiver that is not seen may be a
        // record: a file with imports may then call a method of another file.
        let aliases = LocalTypeAliases::new(&ast.items);
        let mut defs = Vec::new();
        seen_store::functions(&ast.items, &mut defs);
        let mut bound = BTreeSet::new();
        for (name, def) in &defs {
            let ends = seen_store::ends(&decls, &aliases, def);
            if ends.no_value(store, |_| false) {
                marked.insert((path.clone(), name.clone()));
            }
            if ends.seen || ends.unseen.iter().any(|m| store(m)) {
                some.insert((path.clone(), name.clone()));
            }
            ways.insert((path.clone(), name.clone()), ends);
            bound.extend(names_of(def).map(|local| (name.clone(), local)));
        }
        let mut imports = None;
        for (name, part) in &module.units {
            let Some(rest) = part.strip_prefix(UNREAD_END) else {
                continue;
            };
            let function = (path.clone(), name.clone());
            if let Some((written, callee)) = rest.strip_prefix('@').and_then(|c| c.split_once('@'))
            {
                // A parameter or a local of the name is what the call means.
                if written.is_empty() && bound.contains(&(name.clone(), callee.to_string())) {
                    continue;
                }
                let imports = imports.get_or_insert_with(|| imported(table, ast));
                let called = candidates(table, path, imports, written, callee);
                for one in &called {
                    waiting
                        .entry(one.clone())
                        .or_default()
                        .push(function.clone());
                }
                calls.push((function, called));
            }
        }
    }
    // A name that may mean several functions is refused only when each of them has no number:
    // a right program is never refused for a namesake.
    let mut ready: BTreeMap<&Function, Vec<&Vec<Function>>> = BTreeMap::new();
    for (function, called) in &calls {
        ready.entry(function).or_default().push(called);
    }
    let mut next: Vec<Function> = marked.iter().cloned().collect();
    while let Some(one) = next.pop() {
        for function in waiting.get(&one).into_iter().flatten() {
            if marked.contains(function) {
                continue;
            }
            let all = |called: &&&Vec<Function>| {
                !called.is_empty() && called.iter().all(|c| marked.contains(c))
            };
            let call = |name: &str| {
                let mut closed = ready[function].iter().filter(all);
                closed.any(|called| called.iter().any(|(_, f)| is_called(f, name)))
            };
            let none = ways.get(function);
            if none.is_some_and(|ends| ends.no_value(store, call)) {
                marked.insert(function.clone());
                next.push(function.clone());
            }
        }
    }
    // A read of a function that may have no number is warned.
    some.extend(marked.iter().cloned());
    let mut next: Vec<Function> = some.iter().cloned().collect();
    while let Some(one) = next.pop() {
        for function in waiting.get(&one).into_iter().flatten() {
            let all = |called: &&Vec<Function>| {
                !called.is_empty() && called.iter().all(|c| some.contains(c))
            };
            if !some.contains(function) && ready[function].iter().any(all) {
                some.insert(function.clone());
                next.push(function.clone());
            }
        }
    }
    // Only the closed marks stay: what one file alone says of its own stores is not asked.
    for module in table.modules.values_mut() {
        module
            .units
            .retain(|(_, part)| !part.starts_with(UNREAD_END));
    }
    let doubted = some.difference(&marked).map(|f| (f, UNREAD_SOME));
    for ((path, name), mark) in marked.iter().map(|f| (f, UNREAD_END)).chain(doubted) {
        if let Some(module) = table.modules.get_mut(path) {
            let part = (name.clone(), mark.to_string());
            if !module.units.contains(&part) {
                module.units.push(part);
            }
        }
    }
}

/// Is `function` what a way that calls `name` reaches: by its name, or as a method of a record?
fn is_called(function: &str, name: &str) -> bool {
    let method = function.strip_suffix(name);
    method.is_some_and(|of| of.is_empty() || of.ends_with('_'))
}

/// The parameters and locals of `def`.
fn names_of(def: &crate::ast::FnDefData) -> impl Iterator<Item = String> {
    let mut found: Vec<String> = def.params.iter().map(|p| p.name.clone()).collect();
    for stmt in &def.body {
        nerve_walk::walk(stmt, &mut |node| {
            if let Node::Let { name, .. } = node {
                found.push(name.clone());
            }
        });
    }
    found.into_iter()
}

/// The mutators that some file of the project has as a method of a record.
fn project_methods(table: &ModuleTable) -> BTreeSet<&'static str> {
    let all = table.all_exported_fn_refs();
    let has = |method: &&str| {
        all.iter().any(|(of, f)| {
            !of.starts_with("std.")
                && crate::eval::lower::method_of_record(&f.name, f.param_types.first(), method)
        })
    };
    COLLECTION_MUTATORS.iter().copied().filter(has).collect()
}

/// The modules of the program that `ast` imports, each with the word that it is written as.
fn imported(table: &ModuleTable, ast: &Module) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for item in &ast.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::Import { path, alias, .. } = node else {
                return;
            };
            // `use a.b` names a module, or the name `b` of the module `a`.
            let whole = table.get_import(path);
            let part = || table.get_import(&path[..path.len().saturating_sub(1)]);
            if let Some(module) = whole.or_else(part) {
                let word = module.module_path.rsplit('.').next().unwrap_or_default();
                let word = alias.as_deref().unwrap_or(word);
                found.push((word.to_string(), module.module_path.clone()));
            }
        });
    }
    found.sort();
    found.dedup();
    found
}

/// The functions that the call `written.callee` of the module `path` may reach.
fn candidates(
    table: &ModuleTable,
    path: &str,
    imports: &[(String, String)],
    written: &str,
    callee: &str,
) -> Vec<Function> {
    let has = |module: &str| {
        (table.get(module)).is_some_and(|m| m.exported_fns.iter().any(|f| f.name == callee))
            || (module == path
                && table
                    .get(module)
                    .is_some_and(|m| m.fn_params.contains_key(callee)))
    };
    let of = |module: &str| (module.to_string(), callee.to_string());
    if written.is_empty() {
        if table
            .get(path)
            .is_some_and(|m| m.fn_params.contains_key(callee))
        {
            return vec![of(path)];
        }
        let found = imports.iter().filter(|(_, module)| has(module));
        let found: Vec<Function> = found.map(|(_, module)| of(module)).collect();
        if !found.is_empty() {
            return found;
        }
        let all = table.all_exported_fn_refs().into_iter();
        let named = all.filter(|(_, f)| f.name == callee);
        return named.map(|(module, _)| of(module)).collect();
    }
    let written = written.replace("::", ".");
    let of_word = imports
        .iter()
        .filter(|(word, m)| *word == written && has(m));
    let found: Vec<Function> = of_word.map(|(_, module)| of(module)).collect();
    if !found.is_empty() {
        return found;
    }
    let segments: Vec<String> = written.split('.').map(Into::into).collect();
    let module = table.get_import(&segments);
    module.map(|m| vec![of(&m.module_path)]).unwrap_or_default()
}
