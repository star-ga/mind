// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which project source an import of a captured scope names.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::ast::Module;
use crate::project::active_module_table::ResolvedImportMap;
use crate::project::stdlib::std_source;

use super::ReadSource;

/// Every import path of one source, split into its segments, sorted and deduplicated.
pub(super) fn all_segments(raw: &[String]) -> BTreeSet<Vec<String>> {
    raw.iter()
        .map(|dotted| dotted.split('.').map(str::to_string).collect())
        .collect()
}

/// A sibling may import the entry back (an import cycle). The entry's stem names it only
/// where no other file has that stem, so that it takes no word from another file.
pub(super) fn own_stem(stems: &mut BTreeMap<String, Vec<String>>, entry: &Path, key: &str) {
    if let Some(stem) = entry.file_stem().and_then(|value| value.to_str()) {
        let own = || vec![key.to_string()];
        stems.entry(stem.to_string()).or_insert_with(own);
    }
}

/// Local (non-`std`) import paths, from the PARSER'S OWN record.
///
/// Replaces a hand-rolled walk that recursed into `Node::Block` only. That walk
/// could not see an import inside a function body, a branch, a loop, a match arm
/// or a closure, and it could not see one under an expression wrapper such as a
/// closure bound by `let` — a wildcard arm skips the wrapper before any
/// statement-bearing node is reached. Enumerating containers cannot fix that
/// class; it only moves the boundary.
///
/// `P::import_paths` is pushed unconditionally by both `parse_import` and
/// `parse_use`, and `parse_stmt` accepts those keywords wherever a statement is
/// accepted, so the record is container-independent by construction and is
/// written at parse time — before any question of use, reachability or support.
pub(super) fn local_import_segments(raw: &[String]) -> BTreeSet<Vec<String>> {
    all_segments(raw)
        .into_iter()
        .filter(|segs| !matches!(segs.first().map(String::as_str), Some("std")))
        .collect()
}

/// The module that `path` names among the entry and `candidates`. A `std` path names a
/// project source only if that is not the bundled text: such a source takes the place of
/// the module, as in the executable build.
pub(super) fn resolve(
    path: &[String],
    candidates: &BTreeMap<String, ReadSource>,
    entry: &str,
    stems: &BTreeMap<String, Vec<String>>,
) -> Option<String> {
    if path.first().is_some_and(|root| root == "std") {
        let module = path.join(".");
        let key = format!("crate.{module}");
        let own = candidates.get(&key)?;
        return (std_source(&module) != Some(own.source.as_str())).then_some(key);
    }
    crate::project::artifact::resolve_import_module(
        path,
        |key| key == entry || candidates.contains_key(key),
        |stem| {
            stems
                .get(stem)
                .and_then(|found| (found.len() == 1).then(|| found[0].clone()))
        },
    )
}

/// A `pub import` passes the names on: whoever imports the module reaches its targets too.
pub(super) fn pass_on_public_imports(
    entry: (&str, &Module),
    candidates: &BTreeMap<String, ReadSource>,
    stems: &BTreeMap<String, Vec<String>>,
    resolved: &mut ResolvedImportMap,
) {
    let others = candidates
        .iter()
        .filter_map(|(path, source)| Some((path.as_str(), source.module.as_ref()?)));
    let public = std::iter::once(entry)
        .chain(others)
        .map(|(path, module)| (path.to_string(), public_import_paths(module)))
        .collect::<BTreeMap<_, _>>();
    for ((owner, _), target) in resolved.clone() {
        crate::project::artifact::extend_public_import_targets(
            &owner,
            &target,
            &public,
            |path| resolve(path, candidates, entry.0, stems),
            resolved,
        );
    }
}

pub(super) fn public_import_paths(module: &Module) -> Vec<Vec<String>> {
    let mut paths = Vec::new();
    for item in &module.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            if let crate::ast::Node::Import {
                path, public: true, ..
            } = node
            {
                paths.push(path.clone());
            }
        });
    }
    paths
}

/// Whether a folder above `entry` holds a source for a `std` module that it imports. Only
/// then is a scope worth reading for an entry with no local import.
pub(super) fn std_beside(entry: &Path, imports: &[String]) -> bool {
    let files = all_segments(imports)
        .into_iter()
        .filter(|segs| segs.len() == 2 && segs[0] == "std")
        .map(|segs| format!("{}.mind", segs[1]))
        .collect::<Vec<_>>();
    !files.is_empty()
        && entry.canonicalize().is_ok_and(|entry| {
            entry.ancestors().skip(1).any(|folder| {
                let std = folder.join("std");
                files.iter().any(|file| std.join(file).is_file())
            })
        })
}
