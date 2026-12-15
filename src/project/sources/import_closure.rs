// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The import closure of a project: which walked `.mind` files are translation
//! units of a build that declares no `sources` list. Moved out of `sources.rs`
//! (a file over the size rule) when path dependencies joined the pool.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};

use crate::project::path_deps::{DepRoot, dep_roots_locked};

use super::{collect_sources, module_path_of, resolve_project_entry, resolve_sources};

/// [`resolve_sources`] for a BUILD: the same set plus the modules of each path
/// dependency the closure reaches. A build keys its cache on this set and
/// compiles this set, so both call it. `check` and `test` keep
/// [`resolve_sources`]. A target with a declared `sources` list keeps its list.
pub fn resolve_build_sources(
    project_root: &Path,
    entry: &str,
    declared: Option<&[String]>,
    single_file: bool,
) -> Result<(Vec<PathBuf>, bool)> {
    if single_file || declared.is_some() {
        return resolve_sources(project_root, entry, declared, single_file);
    }
    let deps = dep_roots_locked(project_root)?;
    Ok((import_closure(project_root, entry, &[], &deps)?, false))
}

/// A file's import paths as the parser records them, split into segments. A
/// file that does not parse declares none here; its own compile or check
/// reports the parse error.
fn declared_imports(source: &str) -> Vec<Vec<String>> {
    crate::parser::parse_with_imports(source)
        .map(|(_, imports)| imports)
        .unwrap_or_default()
        .iter()
        .map(String::as_str)
        .map(segments)
        .collect()
}

fn segments(dotted: &str) -> Vec<String> {
    dotted.split('.').map(str::to_string).collect()
}

/// Walked files for one import. The shared resolver names the module. Stem
/// lookup stays index-based. An ambiguous stem names nothing.
fn walked_targets<'a>(
    path: &[String],
    by_key: &'a BTreeMap<String, Vec<usize>>,
    by_stem: &'a BTreeMap<String, Vec<usize>>,
) -> &'a [usize] {
    let resolved = crate::project::artifact::resolve_import_module(
        path,
        |name| by_key.contains_key(name),
        |_| None,
    );
    if let Some(key) = resolved {
        return by_key.get(&key).map(Vec::as_slice).unwrap_or(&[]);
    }
    let stem = path.first().and_then(|name| by_stem.get(name.as_str()));
    match (path, stem) {
        ([name], Some(found)) if name != "std" && found.len() == 1 => found,
        _ => &[],
    }
}

/// Source set with no declared list: the entry, top-level siblings, `roots`,
/// and files reached through imports. An item path reaches the longest module
/// prefix, so a nested file that item names is linked. A subdirectory file
/// nothing imports stays out. Order is the walk's byte order, then each path
/// dependency (by name) in its own byte order. A dependency module is a member
/// only when something imports it.
pub(super) fn import_closure(
    project_root: &Path,
    entry: &str,
    roots: &[(&Path, &[String])],
    deps: &[DepRoot],
) -> Result<Vec<PathBuf>> {
    let mut walked = collect_sources(project_root, entry)?;
    let entry_path = resolve_project_entry(project_root, entry)?;
    let source_root = entry_path.parent().unwrap_or(project_root);
    let canonical = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let entry_source = fs::read_to_string(&entry_path)
        .map_err(|e| anyhow!("cannot read entry {}: {e}", entry_path.display()))?;
    let mut pending = declared_imports(&entry_source);
    let mut members = BTreeSet::from([entry_path.clone()]);
    for (root, imports) in roots {
        members.insert(canonical(root));
        pending.extend(imports.iter().map(String::as_str).map(segments));
    }
    let mut included = BTreeSet::new();
    let mut top_level = Vec::new();
    let mut by_key = BTreeMap::<String, Vec<usize>>::new();
    let mut by_stem = BTreeMap::<String, Vec<usize>>::new();
    for (index, path) in walked.iter().enumerate() {
        by_key
            .entry(module_path_of(path, source_root))
            .or_default()
            .push(index);
        // A root, or a top-level module in the entry's own directory, is a
        // member; leaving it out of the stem index keeps a bare import from
        // turning ambiguous on a file that is already in the set.
        if members.contains(&canonical(path)) {
            included.insert(index);
        } else if path.parent() == Some(source_root) {
            top_level.push(index);
        } else if let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) {
            by_stem.entry(stem.to_string()).or_default().push(index);
        }
    }
    let primary_len = walked.len();
    for dep in deps {
        for file in &dep.files {
            let key = module_path_of(file, &dep.root);
            if key == "crate" {
                continue;
            }
            let clash = by_key.get(&key).map(|found| &walked[found[0]]);
            if let Some(other) = clash.or_else(|| walked[..primary_len].iter().find(|p| *p == file))
            {
                return Err(anyhow!(
                    "module `{key}` of path dependency `{}` ({}) is also in {}: a module name may \
                     live in one source root only",
                    dep.name,
                    file.display(),
                    other.display()
                ));
            }
            by_key.entry(key).or_default().push(walked.len());
            if let Some(stem) = file.file_stem().and_then(|stem| stem.to_str()) {
                by_stem
                    .entry(stem.to_string())
                    .or_default()
                    .push(walked.len());
            }
            walked.push(file.clone());
        }
    }
    let read_imports = |path: &Path| -> Result<Vec<Vec<String>>> {
        let source = fs::read_to_string(path)
            .map_err(|e| anyhow!("cannot read project source {}: {e}", path.display()))?;
        Ok(declared_imports(&source))
    };
    // The entry directory's modules are members; their imports are followed.
    for index in top_level {
        included.insert(index);
        pending.extend(read_imports(&walked[index])?);
    }
    while let Some(path) = pending.pop() {
        if path.is_empty() {
            continue;
        }
        for &index in walked_targets(&path, &by_key, &by_stem) {
            if included.insert(index) {
                pending.extend(read_imports(&walked[index])?);
            }
        }
    }
    // One object file per stem: a dependency file that shares its stem with
    // another member would overwrite that member's object.
    let mut stems = BTreeMap::<&OsStr, usize>::new();
    for &index in &included {
        let stem = walked[index].file_stem().unwrap_or_default();
        if let Some(&first) = stems.get(stem) {
            if first >= primary_len || index >= primary_len {
                // `index` follows `first` and dependency files come last.
                let owner = deps.iter().find(|dep| walked[index].starts_with(&dep.root));
                return Err(anyhow!(
                    "{} and {} share the file name `{}`: path dependency `{}` may not reuse the \
                     file name of another module of the build",
                    walked[first].display(),
                    walked[index].display(),
                    stem.to_string_lossy(),
                    owner.map_or("", |dep| dep.name.as_str())
                ));
            }
        }
        stems.entry(stem).or_insert(index);
    }
    Ok(walked
        .into_iter()
        .enumerate()
        .filter_map(|(index, path)| included.contains(&index).then_some(path))
        .collect())
}
