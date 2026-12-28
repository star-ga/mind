// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The modules of the project-root `tests` folder. No build compiles them, so
//! the walk leaves them out; a test file still imports them as `tests.<name>`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;

use super::{canonical_project_root, import_closure, resolve_project_entry};
use crate::project::path_deps::DepRoot;

/// The import closure of the entry and of the analysed `file`, with the modules
/// of the `tests` folder that `file` imports.
pub(super) fn closure(
    project_root: &Path,
    entry: &str,
    file: &Path,
    imports: &[String],
    deps: &[DepRoot],
) -> Result<Vec<PathBuf>> {
    let helpers = imported_by(project_root, entry, file, imports)?;
    let more = helpers
        .iter()
        .map(|(module, uses)| (module.as_path(), uses.as_slice()));
    let roots: Vec<_> = [(file, imports)].into_iter().chain(more).collect();
    let mut files = import_closure(project_root, entry, &roots, Some(deps))?;
    files.extend(helpers.iter().map(|(module, _)| module.clone()));
    Ok(files)
}

/// The files of `<project>/tests` that `file` imports, directly or through one
/// of them, each with its import paths, in path order. Empty unless `file` lies
/// in that folder and the entry lies at the project root, where the module name
/// of such a file is `tests.<name>`.
fn imported_by(
    project_root: &Path,
    entry: &str,
    file: &Path,
    imports: &[String],
) -> Result<Vec<(PathBuf, Vec<String>)>> {
    let root = canonical_project_root(project_root)?;
    let at_root = resolve_project_entry(&root, entry)?.parent() == Some(root.as_path());
    let file = file.canonicalize().unwrap_or_else(|_| file.to_path_buf());
    if !at_root || !file.starts_with(root.join("tests")) {
        return Ok(Vec::new());
    }
    let mut found = BTreeMap::new();
    let mut pending = imports.to_vec();
    while let Some(import) = pending.pop() {
        let path = import.strip_prefix("crate.").unwrap_or(&import);
        let mut parts: Vec<&str> = path.split('.').collect();
        if parts.first() != Some(&"tests") {
            continue;
        }
        // The longest prefix that is a file: an item path names its module.
        while parts.len() > 1 {
            let mut module = root.clone();
            module.extend(&parts);
            module.set_extension("mind");
            parts.pop();
            let Ok(real) = module.canonicalize() else {
                continue;
            };
            if !real.is_file() || !real.starts_with(&root) {
                continue;
            }
            if real != file && !found.contains_key(&module) {
                // A module that does not parse is reported when it is captured.
                let parsed = crate::parser::parse_with_imports(&fs::read_to_string(&real)?);
                let next = parsed.map(|(_, paths)| paths).unwrap_or_default();
                pending.extend(next.iter().cloned());
                found.insert(module, next);
            }
            break;
        }
    }
    Ok(found.into_iter().collect())
}
