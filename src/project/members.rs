// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a module gives under a name that is written behind it, `limits.f`.
//!
//! The answer is the declaration of that module, never a name of another one: the parser folds
//! `limits.f` to `f`, and the bare `f` may be a function of any module.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

#[path = "members/given.rs"]
mod given;
#[path = "members/imported.rs"]
mod imported;
#[path = "members/root.rs"]
mod root;
pub(crate) use given::{given_by, in_program, unexported};
pub(crate) use imported::{functions_imported, imports_function};

use super::index::last_part;
use super::{ModuleExports, ModuleTable, collect_module_exports, module_path_of};
use crate::ast::{Node, TypeAnn};
use crate::project::{active_module_table as active, stdlib};
use crate::type_checker::qualified_imports::Member;

/// The names behind a module: the module of each, and whether it is the only one that has it.
pub(crate) type Behind = BTreeMap<(String, Member), (String, bool)>;

/// The exported names of a module, each with its kind.
pub(crate) type Members = BTreeSet<(String, Member)>;

/// What a module says of its names, for a name that is written behind it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Names {
    /// Each exported declaration with its kind, also a constant that `prune_exported` hides.
    pub(crate) members: Members,
    /// The imports that the module gives on ([`passed_on`]).
    passed_on: Vec<(String, Option<String>)>,
    /// The path of each import, with `pub` or without.
    pub(crate) imports: Vec<String>,
    /// Each declaration but those of `extern "C"`, also one that the export list leaves out.
    defined: Members,
    /// The fields of each struct whose field types name no other declaration.
    layouts: BTreeMap<String, String>,
}

impl Names {
    pub(super) fn of(module: &str, items: &[&Node], exported: Option<&[String]>) -> Self {
        let members = declared(items, exported);
        let mut bodies = items.to_vec();
        bodies.retain(|item| !matches!(item, Node::ExternBlock { .. }));
        let layouts = items.iter().filter_map(|item| match item {
            Node::StructDef { name, fields, .. } if fields.iter().all(|f| plain(&f.ty)) => {
                let layout = fields.iter().map(|f| format!("{}: {:?}; ", f.name, f.ty));
                Some((name.clone(), layout.collect()))
            }
            _ => None,
        });
        let imports = items.iter().filter_map(|item| match item {
            Node::Import { path, .. } => Some(path.join(".")),
            _ => None,
        });
        Names {
            passed_on: passed_on(module, items, exported, &members),
            members,
            imports: imports.collect(),
            defined: declared(&bodies, None),
            layouts: layouts.collect(),
        }
    }
}

/// Is `ty` the same type in every module?
fn plain(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32
        | TypeAnn::ScalarI64
        | TypeAnn::ScalarU32
        | TypeAnn::ScalarF32
        | TypeAnn::ScalarF64
        | TypeAnn::ScalarBool => true,
        TypeAnn::Named(name) => {
            ["i8", "i16", "u8", "u16", "u64", "String"].contains(&name.as_str())
        }
        TypeAnn::Array { element, .. } => plain(element),
        _ => false,
    }
}

/// The names that a module declares and exports. `exported` is its export list, if it has one.
/// A constant without `pub` counts too: its read is refused from 0.11 on.
fn declared(items: &[&Node], exported: Option<&[String]>) -> Members {
    let mut out = Members::new();
    for item in items {
        let (name, kind) = match item {
            Node::FnDef(fd, _) => (&fd.name, Member::Function),
            Node::Const { name, .. } | Node::ExternConst { name, .. } => (name, Member::Constant),
            Node::StructDef { name, .. }
            | Node::EnumDef { name, .. }
            | Node::TypeAlias { name, .. } => (name, Member::Type),
            Node::ExternBlock { fns, .. } => {
                let names = fns.iter().map(|f| (f.name.clone(), Member::Function));
                out.extend(names);
                continue;
            }
            _ => continue,
        };
        out.insert((name.clone(), kind));
    }
    out.retain(|(name, _)| exported.is_none_or(|list| list.contains(name)));
    out
}

/// The imports whose names a module gives on: each `pub import`, each import of a std module
/// (`std.mic_record` gives the names of its two parts), and for a name of the export list that the
/// module does not declare every import, for that name.
fn passed_on(
    module: &str,
    items: &[&Node],
    exported: Option<&[String]>,
    members: &Members,
) -> Vec<(String, Option<String>)> {
    let foreign = exported.unwrap_or_default().iter();
    let own = |name: &String| members.iter().any(|(known, _)| known == name);
    let foreign: Vec<&String> = foreign.filter(|name| !own(name)).collect();
    let mut out = Vec::new();
    for item in items {
        let Node::Import { path, public, .. } = item else {
            continue;
        };
        if *public || module.starts_with("std.") {
            out.push((path.join("."), None));
        }
        let named = foreign.iter().map(|n| (path.join("."), Some((*n).clone())));
        out.extend(named);
    }
    out
}

/// The names behind the module of `import`, by imports with and without `pub`: the module of each,
/// as an import names it, and whether no other module that lowering asks for `file` has another
/// one of that name. A struct with the same fields is the same one; a constant is never the only
/// one, for it needs an export. Empty for a file that is not in the table.
pub(crate) fn behind(import: &str, file: Option<&str>) -> Behind {
    let current = crate::qualified_enums::current_module_path();
    active::with(|table| {
        // `mindc check` of a folder names no module: the longest path of the file that is known.
        let of_file = || {
            let file = Path::new(file?);
            let paths = file
                .ancestors()
                .skip(1)
                .map(|root| module_path_of(file, root));
            paths
                .filter(|path| table.is_some_and(|table| table.get(path).is_some()))
                .last()
        };
        let (Some(table), Some(from)) = (table, current.or_else(of_file)) else {
            return Behind::new();
        };
        let named = |from: &str, import: &str| {
            let mut found = modules(Some(table), Some(from), import);
            if let (true, Some((module, _))) = (found.is_empty(), import.rsplit_once('.')) {
                found = modules(Some(table), Some(from), module);
            }
            let paths = found.into_iter().map(|module| module.module_path.clone());
            paths.collect()
        };
        let links = table.modules.iter().map(|(path, module)| {
            let imports = module.names.imports.iter();
            let targets = imports.map(|import| named(path, import));
            (path, targets.collect())
        });
        let links: BTreeMap<_, Vec<Vec<String>>> = links.collect();
        let reach = |mut open: Vec<String>| {
            let mut out = BTreeSet::new();
            while let Some(path) = open.pop() {
                if out.insert(path.clone()) {
                    open.extend(links.get(&path).into_iter().flatten().flatten().cloned());
                }
            }
            out
        };
        // A program is what one module reaches: a test beside the file is another program.
        let programs = links.keys().map(|path| reach(vec![path.to_string()]));
        let linked: BTreeSet<_> = programs.filter(|p| p.contains(&from)).flatten().collect();
        let linked: Vec<_> = linked.iter().filter_map(|path| table.get(path)).collect();
        let all: Vec<_> = table.modules.values().collect();
        let given = reach(named(&from, import));
        // A function of the program stands in the place of one of a std module that `file` imports.
        let counts = |m: &&&ModuleExports| {
            !m.module_path.starts_with("std.") || given.contains(&m.module_path)
        };
        let mut out = Behind::new();
        for module in given.iter().filter_map(|path| table.get(path)) {
            let path = module.module_path.as_str();
            let short = path
                .rsplit('.')
                .next()
                .filter(|_| !path.starts_with("std."));
            for name in module.names.members.intersection(&module.names.defined) {
                // Lowering reads the layout of a type in each module of the project, linked or not.
                let pool = match name.1 {
                    Member::Function => &linked,
                    Member::Type => &all,
                    Member::Constant => &linked,
                };
                let mut owners = pool
                    .iter()
                    .filter(counts)
                    .filter(|m| m.names.defined.contains(name));
                let layout = module.names.layouts.get(&name.0);
                let only = || match name.1 {
                    Member::Constant => false,
                    Member::Function => owners.count() == 1,
                    Member::Type => {
                        let same = |m: &&&ModuleExports| m.names.layouts.get(&name.0) == layout;
                        let first = owners.next();
                        owners.next().is_none_or(|second| {
                            layout.is_some()
                                && first.iter().chain([&second]).all(same)
                                && owners.all(|m| same(&m))
                        })
                    }
                };
                out.entry(name.clone())
                    .or_insert_with(|| (short.unwrap_or(path).to_string(), only()));
            }
        }
        out
    })
}

/// The names that the module of `import` gives to the module that is read. An import of one item
/// (`import limits.f;`) gives that item. Empty for a module that nobody knows.
pub(crate) fn of_import(import: &str) -> Members {
    let mut out = Members::new();
    let current = crate::qualified_enums::current_module_path();
    active::with(|table| {
        gather(
            table,
            current.as_deref(),
            import,
            &mut BTreeSet::new(),
            &mut out,
        );
    });
    out
}

fn gather(
    table: Option<&ModuleTable>,
    from: Option<&str>,
    import: &str,
    open: &mut BTreeSet<(String, String)>,
    out: &mut Members,
) {
    // Two modules can give on each other.
    let question = (from.unwrap_or_default().to_string(), import.to_string());
    if !open.insert(question.clone()) {
        return;
    }
    let mut item = None;
    let mut found = modules(table, from, import);
    if let (true, Some((module, name))) = (found.is_empty(), import.rsplit_once('.')) {
        found = modules(table, from, module);
        item = Some(name);
    }
    for module in found {
        let mut names = module.names.members.clone();
        for (path, only) in &module.names.passed_on {
            let mut more = Members::new();
            gather(table, Some(&module.module_path), path, open, &mut more);
            more.retain(|(name, _)| only.as_ref().is_none_or(|only| only == name));
            names.append(&mut more);
        }
        names.retain(|(name, _)| item.is_none_or(|item| item == name));
        out.append(&mut names);
    }
    open.remove(&question);
}

/// The module that declares the constant `name` that `module` gives on by its imports, when
/// exactly one does.
pub(crate) fn constant_given(module: &str, name: &str) -> Option<String> {
    let asked = (name.to_string(), Member::Constant);
    let mut found = active::with(|table| given_on(table, vec![module.to_string()], &asked));
    found.pop_first().filter(|_| found.is_empty())
}

/// The modules that declare a function `name` that the module of `import` gives on, in the order
/// of their names. One without `pub` is among them.
pub(crate) fn functions_given(import: &str, name: &str) -> BTreeSet<String> {
    let current = crate::qualified_enums::current_module_path();
    let asked = (name.to_string(), Member::Function);
    active::with(|table| {
        let from = current.as_deref();
        let mut targets = modules(table, from, import);
        if let (true, Some((module, _))) = (targets.is_empty(), import.rsplit_once('.')) {
            targets = modules(table, from, module);
        }
        let targets = targets.iter().map(|module| module.module_path.clone());
        given_on(table, targets.collect(), &asked)
    })
}

/// The modules that declare `asked` and that one of `open` gives on by its imports.
fn given_on(
    table: Option<&ModuleTable>,
    mut open: Vec<String>,
    asked: &(String, Member),
) -> BTreeSet<String> {
    let (mut found, mut seen) = (BTreeSet::new(), BTreeSet::new());
    let name = asked.0.as_str();
    while let Some(path) = open.pop() {
        // A std module that nothing linked so far is not in the table.
        let bundled = || match path.starts_with("std.") {
            true => modules(table, None, &path).pop(),
            false => None,
        };
        let known = table.and_then(|table| table.modules.shared(&path)).cloned();
        let Some(module) = known.or_else(bundled) else {
            continue;
        };
        for (import, only) in &module.names.passed_on {
            if only.as_ref().is_some_and(|only| only != name) {
                continue;
            }
            let mut targets = modules(table, Some(&path), import);
            let whole = import.rsplit_once('.').filter(|(_, item)| *item == name);
            if let (true, Some((of, _))) = (targets.is_empty(), whole) {
                targets = modules(table, Some(&path), of);
            }
            for target in targets {
                if target.names.members.contains(asked) {
                    found.insert(target.module_path.clone());
                } else if seen.insert(target.module_path.clone()) {
                    open.push(target.module_path.clone());
                }
            }
        }
    }
    found
}

/// The modules that `import` can name. The build resolves the path; `mindc check` of a folder has
/// no project, so each module whose path ends with the written one is meant.
fn modules(
    table: Option<&ModuleTable>,
    from: Option<&str>,
    import: &str,
) -> Vec<Arc<ModuleExports>> {
    if import.starts_with("std.") {
        // A file `std/x.mind` of the project stands in the place of the bundled module.
        let own = format!("crate.{import}");
        let known = table.map(|table| &table.modules);
        let known = known.and_then(|all| all.shared(&own).or_else(|| all.shared(import)));
        let bundled = || {
            let ast = stdlib::bundled_module_ast(import)?;
            Some(Arc::new(collect_module_exports(import, ast)))
        };
        let builtin = || stdlib::BUILTIN_STD_MODULES.contains(&import).then(builtins);
        let builtin = || builtin().map(Arc::new);
        return known
            .cloned()
            .or_else(bundled)
            .or_else(builtin)
            .into_iter()
            .collect();
    }
    let Some(table) = table else {
        return Vec::new();
    };
    let ends = |module: &str, path: &str| {
        let head = module.strip_suffix(path);
        !module.starts_with("std.") && head.is_some_and(|h| h.is_empty() || h.ends_with('.'))
    };
    let path: Vec<String> = import.split('.').map(str::to_string).collect();
    let resolved = active::resolve_import(from, &path);
    // The target of an import of one item is the module of the item.
    if let Some(module) = resolved.filter(|module| ends(module, &path[path.len() - 1])) {
        let module = table.modules.shared(&module);
        return module.cloned().into_iter().collect();
    }
    let short = import.strip_prefix("crate.").unwrap_or(import);
    let same_end = table.modules.ending(last_part(short));
    let found = same_end.filter(|module| ends(&module.module_path, short));
    found.cloned().collect()
}

/// `std.math` and its like have no source: their functions are the builtins.
fn builtins() -> ModuleExports {
    let names = crate::type_checker::resolve::BARE_BUILTINS.iter();
    let members = names.map(|n| (n.to_string(), Member::Function)).collect();
    ModuleExports {
        names: Names {
            members,
            ..Default::default()
        },
        ..Default::default()
    }
}
