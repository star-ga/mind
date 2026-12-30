// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions of other modules that a call means in `mindc test`.

use std::collections::BTreeSet;

use crate::ast::Node;
use crate::eval::EvalBindings;
use crate::parser::import_words::{Meant, Words};
use crate::parser::{EvalImportRef, EvalImportRefKind};
use crate::project::module_table::members::{behind, constant_given, functions_given, of_import};
use crate::project::program_names;
use crate::project::single_file_scope::ProjectScope;
use crate::project::stdlib::declared_std_module;
use crate::test::std_import_fns::std_link_set::{AMBIENT_STD, runtime_stands_first};
use crate::test::top_level;
use crate::type_checker::qualified_imports::Member;

/// The module that declares the name of `import.symbol` in `owner`: the written one. For a call
/// else the one that it gives on, else the only one behind it. The type check of a build takes
/// the same calls (`qualified_imports::written`).
pub(super) fn declaring<'s>(
    scope: &'s ProjectScope,
    owner: &str,
    import: &[String],
    reference: &EvalImportRef,
) -> Option<&'s str> {
    let symbol = reference.symbol.as_str();
    let written = scope.resolve_import_path(owner, import)?;
    if scope.resolves_imported_symbol(owner, import, symbol) {
        return Some(written);
    }
    let items = |module: &str| {
        let mut sources = scope.sources().iter();
        let source = sources.find(|source| source.module_path() == module);
        // A module of std is no source of the program.
        let of_std = || declared_std_module(module);
        let module = source.map(|source| source.module()).or_else(of_std);
        module.map_or_else(Vec::new, |module| top_level::refs(&module.items))
    };
    let constant = |item: &&Node| match item {
        Node::Const { name, .. } | Node::ExternConst { name, .. } => name == symbol,
        _ => false,
    };
    let declares = |item: &&Node| match item {
        Node::FnDef(function, _) => function.name == symbol,
        Node::ExternBlock { fns, .. } => fns.iter().any(|function| function.name == symbol),
        _ => false,
    };
    if !matches!(reference.kind, EvalImportRefKind::Call) {
        // A constant that the written module gives on by its imports, as a build takes it.
        if items(written).iter().any(constant) {
            return None;
        }
        let declared = constant_given(written, symbol)?;
        let mut paths = scope.sources().iter().map(|source| source.module_path());
        return paths.find(|path| *path == declared);
    }
    let (path, name) = (import.join("."), (symbol.to_string(), Member::Function));
    let given = of_import(&path).contains(&name);
    let only = || {
        behind(&path, None)
            .get(&name)
            .is_some_and(|(_, only)| *only)
    };
    if !given && (items(owner).iter().any(declares) || !only()) {
        return None;
    }
    let search = |public_only: bool| {
        let (mut open, mut seen, mut found) = (vec![written], BTreeSet::new(), BTreeSet::new());
        while let Some(module) = open.pop() {
            if !seen.insert(module) {
                continue;
            }
            for item in items(module) {
                let Node::Import { path, public, .. } = item else {
                    continue;
                };
                let Some(target) = scope.resolve_import_path(module, path) else {
                    continue;
                };
                // `import shapes.area;` gives `area` alone.
                let last = path.last().map(String::as_str);
                let whole = target.rsplit('.').next() == last;
                if public_only && !public || !whole && last != Some(symbol) {
                    continue;
                }
                if scope.resolves_imported_symbol(module, path, symbol) {
                    found.insert(target);
                } else {
                    open.push(target);
                }
            }
        }
        found
    };
    let mut found = search(given);
    if found.is_empty() && given {
        // An `export { area }` gives on the function of an import without `pub`.
        found = search(false);
    }
    if found.len() > 1 {
        // A module that has the name without `pub` does not pass it on.
        use crate::project::active_module_table::with;
        found.retain(|module| !with(|t| t.is_some_and(|t| t.is_unshown(module, symbol))));
    }
    found.pop_first().filter(|_| found.is_empty())
}

/// Has the module `of` the function or the constant `name` without `pub`?
fn unshown(of: &str, name: &str) -> bool {
    crate::project::active_module_table::with(|t| t.is_some_and(|t| t.is_unshown(of, name)))
}

/// Gives the module `of` a function `name` of its own out, one that stands before a function of the
/// program without `pub`? A late one of the runtime stands behind it.
fn shows(of: &str, name: &str) -> bool {
    if AMBIENT_STD.contains(&of) {
        return runtime_stands_first(name);
    }
    let has = crate::project::active_module_table::with(|t| {
        let module = t?.get(of)?;
        Some(module.exported_fns.iter().any(|f| f.name == name))
    });
    has == Some(true) && !unshown(of, name)
}

/// The import that `word` means for `reference` (`import_words`), as in the build. `Err` says what
/// refuses the word, in the text of the check of a build.
pub(super) fn meant_import<'i>(
    owner: &str,
    word: &str,
    (imports, words): (&'i [Vec<String>], &Words),
    scope: &ProjectScope,
    reference: &EvalImportRef,
) -> Result<Option<&'i Vec<String>>, &'static str> {
    use crate::project::active_module_table::with;
    let symbol = reference.symbol.as_str();
    let find = |path: &str| imports.iter().find(|i| i.join(".") == path);
    let declared =
        |path: &str| find(path).and_then(|import| declaring(scope, owner, import, reference));
    // A function without `pub` counts only where no module of the word gives the name out.
    let found = words.meant_given(word, |path| {
        let Some(module) = declared(path) else {
            return (false, false);
        };
        let kept = with(|t| t.is_some_and(|t| t.is_unshown(module, symbol)));
        (!kept, kept)
    });
    match found {
        Meant::One(path) => Ok(find(path)),
        Meant::Two => Err("names two modules, write the whole path"),
        Meant::Taken => Err("is a name of this file, write the name that `as` gave the import"),
        Meant::Unknown => Ok(None),
    }
}

/// Bind each call of `module` whose name the program shares with std to the function that the
/// objects of a build give it (`link_names`): a bare binding knows the names, not the calls.
#[cfg(feature = "mlir-build")]
pub(super) fn bind_contested_calls(
    owner: &str,
    module: &crate::ast::Module,
    bindings: &mut EvalBindings,
) {
    use crate::project::link_names::{FileScope, contested_calls};
    let _file = FileScope::install(module);
    for (span, of, name) in contested_calls() {
        bindings.insert(owner, span, crate::eval::EvalBindingKind::Call, &of, &name);
    }
}

/// Bind the bare calls `owner` may make into the exported functions of the
/// modules its own imports select, mirroring the type checker's
/// lexical-then-imported order for unqualified callees. Sibling project
/// exports bind at full priority. Bundled `std` exports bind at lower
/// priority (never stealing or ambiguifying a name a source module already
/// owns), because a linked module's body must reach its own `std` imports
/// through the same owner-scoped path as its sibling imports.
pub(super) fn bind_bare_imported_calls(
    owner: &str,
    imports: &[Vec<String>],
    scope: &ProjectScope,
    linked_owners: &BTreeSet<String>,
    bindings: &mut EvalBindings,
) {
    let mut bound = BTreeSet::new();
    for import in imports {
        let Some(target) = scope.resolve_import_path(owner, import) else {
            continue;
        };
        if target == owner {
            continue;
        }
        if let Some(names) = std_exported_fn_names(target) {
            for name in &names {
                if scope.resolves_imported_symbol(owner, import, name) {
                    bindings.insert_std_imported_call(owner, target, name);
                }
            }
            continue;
        }
        if !linked_owners.contains(target) {
            continue;
        }
        let Some(source) = scope
            .sources()
            .iter()
            .find(|source| source.module_path() == target)
        else {
            continue;
        };
        let yielding = program_names::yielding(source.module(), runtime_stands_first, imports);
        // `use side.name` names the item: the build takes it, with or without `pub`.
        let item = import.last().map(String::as_str);
        let item = item.filter(|last| target.rsplit('.').next() != Some(*last));
        // A function without `pub` hides none that another import gives out, and the import of
        // another item gives no function that has the name of a variant (`bare_select`).
        let yields = |name: &String| {
            let mut others = imports
                .iter()
                .filter_map(|i| scope.resolve_import_path(owner, i));
            yielding.contains(name)
                || item.is_some() && program_names::is_variant(name)
                || unshown(target, name)
                    && others.any(|other| other != target && shows(other, name))
        };
        for node in top_level::refs(&source.module().items) {
            if let Node::FnDef(function, _) = node {
                if (item == Some(function.name.as_str()) || !yields(&function.name))
                    && scope.resolves_imported_symbol(owner, import, &function.name)
                {
                    bindings.insert_imported_call(owner, target, &function.name);
                    bound.insert(function.name.clone());
                }
            }
        }
    }
    // What a module gives on by `pub import` stands behind what an import declares itself.
    // So does a part of std, as the one of `std.detmath` with `exp`.
    for path in imports.iter().map(|import| import.join(".")) {
        let own = std_exported_fn_names(&path).unwrap_or_default();
        for (name, kind) in of_import(&path) {
            if kind != Member::Function || bound.contains(&name) || own.contains(&name) {
                continue;
            }
            let given = functions_given(&path, &name);
            let mut of_program = given
                .iter()
                .filter(|module| linked_owners.contains(*module));
            if let Some(module) = of_program.next() {
                bindings.insert_imported_call(owner, module, &name);
            } else if let Some(module) = given.first() {
                bindings.insert_std_imported_call(owner, module, &name);
            }
        }
    }
}

/// Bind the bare constants `owner` may reference from the exported constants
/// of the project modules its own imports select, mirroring the type checker's
/// lexical-then-imported order for unqualified names. Bundled `std` modules
/// keep their established resolution and are not bound here. A constant without `pub` hides none
/// that another import gives out.
pub(super) fn bind_bare_imported_values(
    owner: &str,
    imports: &[Vec<String>],
    scope: &ProjectScope,
    linked_owners: &BTreeSet<String>,
    bindings: &mut EvalBindings,
) {
    let targets = || {
        let of = |import: &Vec<String>| scope.resolve_import_path(owner, import);
        imports.iter().filter_map(of)
    };
    let given = |module: &str, name: &str| {
        !unshown(module, name)
            && crate::project::active_module_table::exports(module, name) == Some(true)
    };
    for import in imports {
        let Some(target) = scope.resolve_import_path(owner, import) else {
            continue;
        };
        if target == owner || target.starts_with("std.") || !linked_owners.contains(target) {
            continue;
        }
        let Some(source) = scope
            .sources()
            .iter()
            .find(|source| source.module_path() == target)
        else {
            continue;
        };
        for item in top_level::refs(&source.module().items) {
            if let Node::Const { name, .. } = item {
                let hidden = unshown(target, name) && targets().any(|other| given(other, name));
                if !hidden && scope.resolves_imported_symbol(owner, import, name) {
                    bindings.insert_imported_value(owner, target, name);
                }
            }
        }
    }
}

/// FnDef names of bundled `std` module `path` (`std.sha256` -> [`"sha256"`,
/// ...]), or `None` for a path that is not a bundled module, so the binder
/// above can resolve `std` targets that are absent from `scope.sources()`.
/// Only the modules a program imports are parsed (once per process).
fn std_exported_fn_names(path: &str) -> Option<Vec<String>> {
    let module = crate::project::stdlib::bundled_module_ast(path)?;
    Some(
        top_level::refs(&module.items)
            .into_iter()
            .filter_map(|item| match item {
                Node::FnDef(function, _) => Some(function.name.clone()),
                _ => None,
            })
            .collect(),
    )
}
