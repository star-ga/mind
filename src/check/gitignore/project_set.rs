// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The file set of a `mindc check` of a project with no path given.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use super::{GitignoreFilter, collect_mind_files};
use crate::project::{ProjectManifest, default_source_set};

/// The file set of a check with no path in `project`: every file of the
/// source set the project's build compiles, so check and build read one set.
/// A member is checked whatever its extension and whatever the ignore file
/// says, because the build compiles it. The ignore filter governs only the
/// discovery walk: one stderr line counts the `*.mind` files that walk finds
/// outside the set, so no walked file leaves the check without a notice.
/// `None` when the manifest gives no source set; the caller then walks as it
/// does with no project. Two files for one module are an error, as in the build.
pub(in crate::check) fn project_set(
    (root, manifest): &(PathBuf, ProjectManifest),
    filter: Option<&GitignoreFilter>,
    repo_root: Option<&Path>,
) -> Result<Option<Vec<PathBuf>>, String> {
    let set = default_source_set(root, manifest).map_err(|e| e.to_string())?;
    let Some(set) = set else {
        return Ok(None);
    };
    // Membership is on canonical paths: the build resolves its sources so.
    let canonical = |path: &PathBuf| path.canonicalize().unwrap_or_else(|_| path.clone());
    let members: BTreeSet<PathBuf> = set.iter().map(canonical).collect();
    // A member is named below `root` as the command line reached it, as a
    // walked file is, so diagnostics keep one path form.
    let canonical_root = canonical(root);
    let spell = |member: &PathBuf| match member.strip_prefix(&canonical_root) {
        Ok(rel) => root.join(rel),
        Err(_) => member.clone(),
    };
    // From the set and not from `members`: a source link is a module under its own name.
    let mut files: Vec<PathBuf> = set.iter().map(spell).collect();
    files.sort();
    files.dedup();
    let mut walked = Vec::new();
    collect_mind_files(root, &mut walked, filter, repo_root)
        .map_err(|e| format!("{}: {e}", root.display()))?;
    let is_outside = |path: &&PathBuf| !members.contains(&canonical(path));
    let outside = walked.iter().filter(is_outside).count();
    if outside > 0 {
        eprintln!(
            "note[check]: {outside} .mind file(s) below {} are not in the project source set; \
             this check did not examine them (give a file or a directory to check them)",
            root.display()
        );
    }
    Ok(Some(files))
}

/// Of a check of folders: the refusal of the project when `files` holds its entry and so its
/// program. Another folder may hold files of several programs.
pub(in crate::check) fn program_refused(
    (root, manifest): &(PathBuf, ProjectManifest),
    files: &[PathBuf],
) -> Result<(), String> {
    let entry = root.join(&manifest.build.entry).canonicalize();
    let is_entry = |file: &PathBuf| file.canonicalize().ok() == entry.as_ref().ok().cloned();
    if entry.is_ok() && files.iter().any(is_entry) {
        default_source_set(root, manifest).map_err(|e| e.to_string())?;
    }
    Ok(())
}
