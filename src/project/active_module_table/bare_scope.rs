// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which modules offer the function that a bare name calls.
//!
//! A captured project scope records the imports of project modules only, so a
//! `std` module that the file imports has to be admitted here: without it a
//! call loses its declared signature.

use std::collections::BTreeSet;

use super::{admitted_import, bare_module_visible, std_in_sight};
use crate::project::module_table::members::functions_given;
use crate::project::module_table::{ExportedFn, ModuleTable};

/// The candidates of one name in the scope of `owner`. An imported `std`
/// module counts only when no candidate is a function of the project: the
/// call then has the types of the project's function. Which of the two the
/// binary calls is decided in `project::link_names`.
pub(super) fn functions<'a>(
    table: &ModuleTable,
    candidates: &[(&'a str, &'a ExportedFn)],
    owner: Option<&str>,
    captured: &Option<BTreeSet<String>>,
) -> Vec<(&'a str, &'a ExportedFn)> {
    // The export list of the file leaves its own function out of the table: no other one answers.
    let own = owner.and_then(|owner| table.get(owner));
    let of_file = |(_, f): &(&str, &ExportedFn)| {
        own.is_some_and(|m| m.unexported_fns.iter().any(|kept| *kept == f.name))
    };
    if candidates.first().is_some_and(of_file) {
        return Vec::new();
    }
    let keep = |visible: &dyn Fn(&str) -> bool| -> Vec<_> {
        let kept = candidates.iter().filter(|(module, _)| visible(module));
        kept.copied().collect()
    };
    let project = keep(&|module| bare_module_visible(module, owner, captured));
    let Some(targets) = captured else {
        return project;
    };
    let given = given_std(table, candidates, owner, targets, &project);
    if !given.is_empty() {
        return given;
    }
    if !project.is_empty() {
        return project;
    }
    // One without `pub` is no candidate any more (`bare_select::drop_private`).
    match candidates
        .iter()
        .any(|(module, _)| !module.starts_with("std."))
    {
        true => Vec::new(),
        false => keep(&std_in_sight),
    }
}

/// The std candidates that an imported module gives on, where no module in sight has the name
/// with `pub` and the file imports no std module that has it.
fn given_std<'a>(
    table: &ModuleTable,
    candidates: &[(&'a str, &'a ExportedFn)],
    owner: Option<&str>,
    targets: &BTreeSet<String>,
    project: &[(&str, &ExportedFn)],
) -> Vec<(&'a str, &'a ExportedFn)> {
    let std = |module: &str| module.starts_with("std.");
    let Some(name) = candidates
        .iter()
        .find(|(m, _)| std(m))
        .map(|(_, f)| &f.name)
    else {
        return Vec::new();
    };
    let shown = project
        .iter()
        .any(|(m, _)| owner == Some(*m) || !table.is_unshown(m, name));
    if shown || candidates.iter().any(|(m, _)| admitted_import(m)) {
        return Vec::new();
    }
    let given: BTreeSet<String> = targets
        .iter()
        .flat_map(|import| functions_given(import, name))
        .filter(|module| std(module))
        .collect();
    let kept = candidates.iter().filter(|(m, _)| given.contains(*m));
    kept.copied().collect()
}
