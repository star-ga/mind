// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The files of a `mindc check` with no path. Moved out of `sources.rs` (a file over the size rule).

use std::path::{Path, PathBuf};

use anyhow::Result;

use super::module_names::TwoFiles;
use super::{resolve_build_sources, resolve_sources};
use crate::project::{ProjectManifest, build_lock::is_temporary_manifest};

/// The source set `mindc build` compiles for the project at `project_root`
/// when it is given no path and no `--target`; `mindc check` with no path
/// analyses exactly these files. `None` when the manifest is the temporary
/// one of a standalone build (never a project), or when it resolves no source
/// set (the build reports that manifest): the caller then keeps every file.
/// Two files for one module are an error here as in the build.
pub fn default_source_set(
    project_root: &Path,
    manifest: &ProjectManifest,
) -> Result<Option<Vec<PathBuf>>> {
    if is_temporary_manifest(&project_root.join("Mind.toml")) {
        return Ok(None);
    }
    let block = manifest.targets.get(manifest.build.target.as_str());
    let declared = block.and_then(|target| target.sources.as_deref());
    let entry = &manifest.build.entry;
    match resolve_build_sources(project_root, entry, declared, false) {
        Err(error) if TwoFiles::of(&error).is_some() => return Err(error),
        Ok((files, _)) if manifest.dependencies.is_empty() => return Ok(Some(files)),
        // The files of a dependency, and a stale lock, are left to the build.
        _ => {}
    }
    let set = resolve_sources(project_root, entry, declared, false);
    Ok(set.ok().map(|(files, _declared)| files))
}
