// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which declaration a bare function name selects among the modules that export it.

use std::collections::BTreeSet;

use super::{
    ADMITTED_IMPORTS, ResolvedImportMap, bare_module_visible, collision_targets, std_in_sight,
};
use crate::project::link_names::{hides_private, meant};
use crate::project::module_table::{ExportedFn, ModuleTable, members::functions_imported};
use crate::project::program_names::{is_variant, std_answers};
use crate::test::std_import_fns::std_link_set::{AMBIENT_STD, LATE_RUNTIME_FNS};
use crate::type_checker::resolve::compiler_answers;

/// `Ok(x)` and the other variants of the language stay what they are beside a function of that name
/// in a file that `owner` does not import: take each candidate out that is no declaration of
/// `owner` and that no import of it gives. An import of a module gives one that is `shown`, also
/// one that it gives on (never a C function, which has no `pub`); `use side.Ok` names it in every
/// case, and `use side.f` gives no `Ok`. `false` for each other name, and for an unknown `owner`.
pub(super) fn keep_variant<T>(
    table: &ModuleTable,
    (owner, name): (Option<&str>, &str),
    shown: impl Fn(&str) -> bool,
    candidates: &mut Vec<(&str, &T)>,
) -> bool {
    if !is_variant(name) || candidates.is_empty() {
        return false;
    }
    let Some(given) = owner.and_then(|owner| functions_imported(table, owner, name)) else {
        return false;
    };
    candidates.retain(|(module, _)| {
        let of_import = given.get(*module);
        owner == Some(*module) || of_import.is_some_and(|item| *item || shown(module))
    });
    true
}

/// Where the objects of the open build give each call of the bare `name` in the file to one
/// module (`link_names`), only its function is a candidate. Else take each function without `pub`
/// of another project module out, where std or the compiler answers the name, or a module that
/// the file imports gives it out. An import of the item (`use side.name`) keeps it.
pub(super) fn drop_private(
    table: &ModuleTable,
    owner: Option<&str>,
    name: &str,
    imports: Option<&ResolvedImportMap>,
    candidates: &mut Vec<(&str, &ExportedFn)>,
) {
    if let Some(one) = meant(name).filter(|one| candidates.iter().any(|(module, _)| module == one))
    {
        return candidates.retain(|(module, _)| *module == one);
    }
    let shown = |module: &str| module.starts_with("std.") || !table.is_unshown(module, name);
    if keep_variant(table, (owner, name), shown, candidates) {
        return;
    }
    program_first(owner, candidates);
    if candidates
        .iter()
        .all(|(module, _)| shown(module) || owner == Some(*module))
    {
        return;
    }
    // A file that is checked alone has no name here: each function of the program is its own.
    if owner.is_none() && table.stands_alone() {
        return;
    }
    let item = |module: &str| {
        let mut all = imports.into_iter().flatten();
        module.rsplit('.').next() != Some(name)
            && all.any(|((reader, path), target)| {
                owner == Some(reader.as_str())
                    && target == module
                    && path.last().is_some_and(|last| last == name)
            })
    };
    let given = || {
        let targets = collision_targets(owner);
        let imported = |module: &str| targets.as_ref().is_some_and(|all| all.contains(module));
        (candidates.iter()).any(|(module, _)| shown(module) && imported(module))
    };
    // `mindc check` has no objects that answer it (`hides_private`).
    let of_std = |module: &str| {
        module.starts_with("std.")
            && !table.is_unshown(module, name)
            && !LATE_RUNTIME_FNS.contains(&name)
            && (AMBIENT_STD.contains(&module) || std_in_sight(module))
    };
    let of_std = || candidates.iter().any(|(module, _)| of_std(module));
    let answered = || hides_private(name, std_in_sight) || std_answers(name);
    if answered() || given() || of_std() || built_in_of_several(table, owner, name) {
        candidates.retain(|(module, _)| shown(module) || owner == Some(*module) || item(module));
    }
}

/// Does the file under check import the program module `module`, or `name` of it? A check of several
/// files has no map of the imports.
fn imported_by_file(module: &str, name: &str) -> bool {
    let is = |path: &String| {
        let path = path.trim_start_matches("crate.");
        let of_item = path
            .strip_suffix(name)
            .and_then(|path| path.strip_suffix('.'));
        let of = of_item.unwrap_or(path);
        let front = module.strip_suffix(of);
        front.is_some_and(|front| front.is_empty() || front.ends_with('.'))
    };
    ADMITTED_IMPORTS.with(|cell| cell.borrow().0.iter().any(is))
}

/// Do several files of the program have the function `name`, each without `pub`, and the compiler
/// one too? No call in `owner` means one of them, so a bare call means the built-in. One such
/// function alone keeps its calls, as in 0.10.8, and so does the one that `owner` imports alone.
pub(crate) fn built_in_of_several(table: &ModuleTable, owner: Option<&str>, name: &str) -> bool {
    let all = || table.exported_fn_candidate_refs(name).into_iter();
    let of_program = || all().filter(|(module, _)| !module.starts_with("std."));
    let imported = || {
        let targets = collision_targets(owner).unwrap_or_default();
        let is = |module: &str| targets.contains(module) || imported_by_file(module, name);
        of_program().filter(|(module, _)| is(module)).count()
    };
    compiler_answers(name)
        && of_program().nth(1).is_some()
        && of_program().all(|(module, _)| table.is_unshown(module, name))
        && imported() != 1
}

/// In a file that is no std module, a bare name of a function of the program means that one and
/// not the function of a std module that nothing imports: no object of the unit has the latter.
/// Without this the two declarations selected none, and the call got the all-`i64` default.
fn program_first(owner: Option<&str>, candidates: &mut Vec<(&str, &ExportedFn)>) {
    let std = |module: &str| module.starts_with("std.");
    if owner.is_some_and(std) || candidates.iter().all(|(module, _)| std(module)) {
        return;
    }
    candidates
        .retain(|(module, _)| !std(module) || std_in_sight(module) || AMBIENT_STD.contains(module));
}

/// The declaring module and signature that lowering takes for a name in `owner`: its own
/// export, else the one export of a module it imports, else the std declaration.
///
/// `captured` names project modules only, because the bundled text satisfies a `std` import
/// (`single_file_scope`). Without the last step a std function lost its types beside a
/// neighbour file, and its call got the all-`i64` default. The std modules are those of the
/// table, as in a project build. Two different declarations select none, and an `extern "C"`
/// declaration of an imported module keeps the name for itself.
pub(super) fn select(
    candidates: &[(&str, &ExportedFn)],
    owner: Option<&str>,
    captured: &Option<BTreeSet<String>>,
    declared_in_c: &BTreeSet<&str>,
) -> Option<(String, ExportedFn)> {
    let taken =
        |(module, function): &(&str, &ExportedFn)| (module.to_string(), (*function).clone());
    if let Some(own) = candidates.iter().find(|(module, _)| owner == Some(*module)) {
        return Some(taken(own));
    }
    let mut imported = candidates
        .iter()
        .filter(|(module, _)| bare_module_visible(module, owner, captured));
    if let Some(first) = imported.next() {
        let unique = imported.next().is_none()
            || (captured.is_none() && candidates.iter().all(|(_, other)| *other == first.1));
        return unique.then(|| taken(first));
    }
    let mut std = candidates.iter().filter(|(module, _)| {
        module.starts_with("std.") && bare_module_visible(module, owner, &None)
    });
    let first = std.next()?;
    if declared_in_c.contains(first.1.name.as_str()) {
        return None;
    }
    std.all(|(_, other)| *other == first.1)
        .then(|| taken(first))
}

/// The names that a module visible in `owner` declares `extern "C"`. Made once for all names of
/// a file: to ask the whole table again for each name makes the check of a file quadratic.
pub(super) fn declared_in_c<'a>(
    owner: Option<&str>,
    captured: &Option<BTreeSet<String>>,
    table: &'a ModuleTable,
) -> BTreeSet<&'a str> {
    table
        .all_exported_extern_refs()
        .into_iter()
        .filter(|(module, _)| bare_module_visible(module, owner, captured))
        .map(|(_, ext)| ext.name.as_str())
        .collect()
}
