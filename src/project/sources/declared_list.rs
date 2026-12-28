// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `sources` list of a target. Moved out of `sources.rs` (a file over the size rule).

use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};

use super::import_closure::{check_declared, imports_folder};
use super::module_names::one_file_each;
use super::{canonical_project_root, project_path, resolve_project_entry};

/// Resolve a target's explicitly declared `sources = [...]` list against the
/// project root, preserving DECLARED order (no sorting — the manifest order is
/// the author's contract). Every declared path must exist: a missing declared
/// source fails the build loudly, because a silently dropped module is exactly
/// the class of bug an explicit source list exists to prevent. The manifest
/// entry is appended when the list omits it, so the entry is always a
/// translation unit of the build (the compile loop keys `is_entry` off it). `analysed` is a file
/// that `check` or `test` reads beside the list, with its imports.
pub(super) fn resolve_declared_sources(
    project_root: &Path,
    declared: &[String],
    entry: &str,
    analysed: Option<(&Path, &[String])>,
) -> Result<Vec<PathBuf>> {
    let root = canonical_project_root(project_root)?;
    let mut sources: Vec<PathBuf> = Vec::with_capacity(declared.len() + 1);
    for decl in declared {
        // Contract: project-root-relative, inside the root, no duplicates.
        // Symlink targets are canonicalised before the containment check.
        let path = project_path(&root, decl, "declared source")?.1;
        if !path.is_file() {
            return Err(anyhow!(
                "declared source not found: {} (listed as \"{}\" in Mind.toml [targets.*].sources)",
                path.display(),
                decl
            ));
        }
        if sources.contains(&path) {
            return Err(anyhow!(
                "declared source \"{}\" appears more than once in Mind.toml [targets.*].sources",
                decl
            ));
        }
        sources.push(path);
    }
    let entry_path = resolve_project_entry(&root, entry)?;
    let entry_canonical = entry_path.clone();
    let entry_listed = sources
        .iter()
        .any(|s| s.canonicalize().unwrap_or_else(|_| s.clone()) == entry_canonical);
    if !entry_listed {
        sources.push(entry_canonical);
    }
    let imported = |key: &str| imports_folder(&root, &sources, analysed, key);
    one_file_each(&sources, &root, &entry_path, imported)?;
    check_declared(&root, &sources, analysed)?;
    Ok(sources)
}
