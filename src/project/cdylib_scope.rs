// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The sources of a `cdylib` build, under the module names that its program uses.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Result, anyhow};

use super::single_file_scope::{
    Discovery, ProjectScope, capture_project_scope_from_texts, discover_with_source,
};
use super::source_snapshot::SourceSnapshot;
use super::substrate_link::{closure_of, drop_project_supplied};

/// The scope of the entry at `entry`, captured from `snapshot`. A source of a path dependency is
/// named below the source root of its own package, as in an executable build: project discovery
/// knows those roots, and every source it reads has to be the captured one.
pub(super) fn capture(
    project_root: Option<&Path>,
    entry: &Path,
    source: &str,
    snapshot: &SourceSnapshot,
    source_root: &Path,
    target_block: &str,
) -> Result<ProjectScope> {
    let deps = match project_root {
        Some(root) => super::path_deps::dep_roots(root)?,
        None => Vec::new(),
    };
    let of_dep = |path: &Path| deps.iter().any(|dep| path.starts_with(&dep.root));
    if snapshot.iter().any(|(path, _)| of_dep(path)) {
        if let Discovery::Project(scope) = discover_with_source(entry, target_block, source)? {
            let changed = scope.sources().iter().find(|read| {
                read.path() != scope.entry()
                    && snapshot.source(read.path()).ok() != Some(read.source())
            });
            let changed = changed.map(|read| read.path().display().to_string());
            return match changed {
                Some(path) => Err(anyhow!("source {path} changed during the build")),
                None => Ok(scope),
            };
        }
    }
    capture_project_scope_from_texts(entry, source, snapshot.iter(), source_root)
}

/// The std modules that a shared library of `scope` links: those that its sources import, save
/// those that the project supplies itself, as in an executable build.
pub(super) fn std_closure(scope: &ProjectScope) -> BTreeSet<&'static str> {
    let linked = || scope.linked_sources();
    let mut closure = closure_of(linked().map(|s| (s.module_path().to_string(), s.source())));
    drop_project_supplied(&mut closure, linked().map(|s| s.module_path()));
    closure
}
