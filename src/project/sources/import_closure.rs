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

use crate::project::artifact::{bare_name, below_target, resolve_import_module};
use crate::project::path_deps::{DepRoot, dep_roots_locked};

use super::module_names::{TwoFiles, one_file_each};
use super::{
    collect_sources, is_reserved_root_stem, module_path_of, resolve_project_entry, resolve_sources,
};

mod candidates;
mod dep_copy;
mod dep_given;
mod dep_imports;
mod readers;
mod root_imports;
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
mod runtime_std;
mod std_modules;
mod std_of_dep;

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
    Ok((
        import_closure(project_root, entry, &[], Some(&deps))?,
        false,
    ))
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
    by_stem: &BTreeMap<String, Vec<String>>,
) -> &'a [usize] {
    let of_key = |key: &String| by_key.get(key).map(Vec::as_slice).unwrap_or(&[]);
    // `std.<m>` names a walked file only as the project's own `std/<m>.mind`.
    if path.first().is_some_and(|first| first == "std") {
        let name = path.get(1).map(|module| format!("crate.std.{module}"));
        return name.as_ref().map(of_key).unwrap_or(&[]);
    }
    let resolved = crate::project::artifact::resolve_import_module(
        path,
        |name| by_key.contains_key(name),
        |_| None,
    );
    if let Some(key) = resolved {
        return of_key(&key);
    }
    let stem = path.first().and_then(|name| by_stem.get(name.as_str()));
    match (path, stem.map(Vec::as_slice)) {
        // Each file of the module, so that a second one is refused and not left out.
        ([name], Some([key])) if name != "std" => of_key(key),
        _ => &[],
    }
}

/// Does the import `path` name the folder `key` of two root files, by its module path or by the name
/// of one of them? `has` knows the module paths.
fn names_folder(path: &[String], key: &str, has: impl Fn(&str) -> bool) -> bool {
    let root_file = |stem: &str| is_reserved_root_stem(stem).then(|| key.to_string());
    let found = resolve_import_module(path, |one| one == key || has(one), root_file);
    found.is_some_and(|found| found == key)
}

/// Does a file of a declared list, or the analysed one beside it, import the folder `key`?
pub(super) fn imports_folder(
    project_root: &Path,
    sources: &[PathBuf],
    analysed: Option<(&Path, &[String])>,
    key: &str,
) -> bool {
    let keys = modules(sources, project_root);
    let texts = sources
        .iter()
        .filter_map(|file| fs::read_to_string(file).ok());
    let analysed = analysed.into_iter().flat_map(|(_, imports)| imports);
    let mut paths = texts
        .flat_map(|text| declared_imports(&text))
        .chain(analysed.map(|path| segments(path)));
    paths.any(|path| names_folder(&path, key, |one| keys.contains(one)))
}

/// Add the module `key` of `file` under the file name that an import may write alone. A file below
/// a nested `target` has none.
fn add_stem(by_stem: &mut BTreeMap<String, Vec<String>>, file: &Path, root: &Path, key: String) {
    let named = file.file_stem().filter(|_| !below_target(file, root));
    if let Some(stem) = named.and_then(|stem| stem.to_str()) {
        let keys = by_stem.entry(stem.to_string()).or_default();
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
}

/// Source set with no declared list: the entry, top-level siblings, `roots`,
/// and files reached through imports. An item path reaches the longest module
/// prefix, so a nested file that item names is linked. A subdirectory file
/// nothing imports stays out. Order is the walk's byte order, then each path
/// dependency (by name) in its own byte order. A dependency module is a member
/// only when something imports it. `None` for `deps` says that nobody asked for the dependencies:
/// then an import that names no file, or two, is no error here.
pub(super) fn import_closure(
    project_root: &Path,
    entry: &str,
    roots: &[(&Path, &[String])],
    known_deps: Option<&[DepRoot]>,
) -> Result<Vec<PathBuf>> {
    let deps = known_deps.unwrap_or_default();
    let mut walked = collect_sources(project_root, entry)?;
    let entry_path = resolve_project_entry(project_root, entry)?;
    let source_root = entry_path.parent().unwrap_or(project_root);
    let canonical = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let entry_source = fs::read_to_string(&entry_path)
        .map_err(|e| anyhow!("cannot read entry {}: {e}", entry_path.display()))?;
    let mut pending = declared_imports(&entry_source);
    // The imports of each file of the root package that is read.
    let mut written = vec![(entry_path.clone(), pending.clone())];
    let mut members = BTreeSet::from([entry_path.clone()]);
    for (root, imports) in roots {
        members.insert(canonical(root));
        let imports: Vec<_> = imports.iter().map(|path| segments(path)).collect();
        written.push((root.to_path_buf(), imports.clone()));
        pending.extend(imports);
    }
    let mut included = BTreeSet::new();
    let mut top_level = Vec::new();
    let mut by_key = BTreeMap::<String, Vec<usize>>::new();
    let mut by_stem = BTreeMap::<String, Vec<String>>::new();
    for (index, path) in walked.iter().enumerate() {
        let key = module_path_of(path, source_root);
        by_key.entry(key.clone()).or_default().push(index);
        // A root, or a top-level module in the entry's own directory, is a
        // member; leaving it out of the stem index keeps a bare import from
        // turning ambiguous on a file that is already in the set.
        if members.contains(&canonical(path)) {
            included.insert(index);
        } else if path.parent() == Some(source_root) {
            top_level.push(index);
        } else {
            add_stem(&mut by_stem, path, source_root, key);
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
            let nested = below_target(file, &dep.root);
            // Below a nested `target`, the module of this project keeps the name, as before. Two
            // dependencies on one folder have one file.
            if clash.is_some_and(|other| nested || other == file) {
                continue;
            }
            if let Some(other) = clash.or_else(|| walked[..primary_len].iter().find(|p| *p == file))
            {
                return Err(TwoFiles::error(format!(
                    "module `{key}` of path dependency `{}` ({}) is also in {}: a module name may \
                     live in one source root only",
                    dep.name,
                    file.display(),
                    other.display()
                )));
            }
            by_key.entry(key.clone()).or_default().push(walked.len());
            add_stem(&mut by_stem, file, &dep.root, key);
            walked.push(file.clone());
        }
    }
    let mut of_deps = Vec::new();
    let mut read_imports = |path: &PathBuf, at: usize| -> Result<Vec<Vec<String>>> {
        let source = fs::read_to_string(path)
            .map_err(|e| anyhow!("cannot read project source {}: {e}", path.display()))?;
        let imports = declared_imports(&source);
        let written = if at < primary_len {
            &mut written
        } else {
            &mut of_deps
        };
        written.push((path.clone(), imports.clone()));
        Ok(imports)
    };
    // The entry directory's modules are members; their imports are followed.
    for index in top_level {
        included.insert(index);
        pending.extend(read_imports(&walked[index], index)?);
    }
    // The project files that an import of `std.<m>` names, by walk index.
    let mut std_files = BTreeMap::<usize, String>::new();
    loop {
        while let Some(path) = pending.pop() {
            if path.is_empty() {
                continue;
            }
            let std_module = path.get(1).filter(|_| path[0] == "std");
            for &index in walked_targets(&path, &by_key, &by_stem) {
                if let Some(module) = std_module {
                    // Only the root package replaces a std module.
                    if index < primary_len && !included.contains(&index) {
                        std_files.insert(index, module.clone());
                    }
                } else if included.insert(index) {
                    pending.extend(read_imports(&walked[index], index)?);
                }
            }
        }
        // Decided last: it depends on what the reached files take from the module.
        let Some((index, module)) = std_files.pop_first() else {
            break;
        };
        let program: Vec<&PathBuf> = included.iter().map(|&at| &walked[at]).collect();
        if std_modules::takes_the_place(&module, &walked[index], &program)? {
            included.insert(index);
            pending.extend(read_imports(&walked[index], index)?);
        }
    }
    let ours = included.range(..primary_len).map(|&at| &walked[at]);
    // Without the dependencies an import of one of their modules looks as one of the folder.
    let imported = |key: &str| {
        let mut paths = written.iter().flat_map(|(_, paths)| paths);
        known_deps.is_some()
            && paths.any(|path| names_folder(path, key, |one| by_key.contains_key(one)))
    };
    one_file_each(ours, source_root, &entry_path, imported)?;
    let names = (&by_key, &by_stem);
    let pool = known_deps
        .map(|_| candidates::Pool::new(&walked, primary_len, &included, names, source_root, deps));
    if let Some(pool) = &pool {
        written.sort();
        root_imports::check(pool, project_root, &written)?;
    }
    dep_imports::check(
        project_root,
        deps,
        &walked,
        &included,
        primary_len,
        |path| walked_targets(path, &by_key, &by_stem),
    )?;
    if let Some(pool) = &pool {
        of_deps.sort();
        root_imports::check_deps(pool, project_root, &of_deps)?;
    }
    std_of_dep::check(deps, &walked, &included, primary_len)?;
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

/// Refuse an import that two files of a declared list can answer. `root` is a file that is analysed
/// beside the list, with its imports.
pub(super) fn check_declared(
    project_root: &Path,
    sources: &[PathBuf],
    root: Option<(&Path, &[String])>,
) -> Result<()> {
    let mut walked = sources.to_vec();
    // The order of the list says nothing here.
    walked.sort();
    let mut by_key = BTreeMap::<String, Vec<usize>>::new();
    let mut by_stem = BTreeMap::<String, Vec<String>>::new();
    let mut bare = BTreeMap::<String, usize>::new();
    for (index, file) in walked.iter().enumerate() {
        let key = module_path_of(file, project_root);
        if let Some(name) = bare_name(&key) {
            *bare.entry(name.to_string()).or_default() += 1;
        }
        by_key.entry(key.clone()).or_default().push(index);
        add_stem(&mut by_stem, file, project_root, key);
    }
    if bare.values().all(|&files| files < 2) && by_stem.values().all(|keys| keys.len() < 2) {
        return Ok(());
    }
    let mut written = Vec::new();
    for file in &walked {
        let source = fs::read_to_string(file)
            .map_err(|e| anyhow!("cannot read project source {}: {e}", file.display()))?;
        written.push((file.clone(), declared_imports(&source)));
    }
    if let Some((file, imports)) = root {
        let imports = imports.iter().map(|path| segments(path)).collect();
        written.push((file.to_path_buf(), imports));
    }
    let included = (0..walked.len()).collect();
    let names = (&by_key, &by_stem);
    let pool = candidates::Pool::new(&walked, walked.len(), &included, names, project_root, &[]);
    root_imports::check(&pool, project_root, &written)
}

/// Does the program at `entry` import a module that `dep` has and the project itself does not?
pub(in crate::project) fn imports_from(
    project_root: &Path,
    entry: &str,
    dep: &DepRoot,
) -> Result<bool> {
    let entry_path = resolve_project_entry(project_root, entry)?;
    let source_root = entry_path.parent().unwrap_or(project_root);
    let own = modules(&collect_sources(project_root, entry)?, source_root);
    let theirs = modules(&dep.files, &dep.root);
    for file in import_closure(project_root, entry, &[], None)? {
        let text = fs::read_to_string(&file)
            .map_err(|e| anyhow!("cannot read project source {}: {e}", file.display()))?;
        for path in declared_imports(&text) {
            if !gives(&own, &path) && gives(&theirs, &path) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The module keys of `files` below `root`, without the crate root.
fn modules(files: &[PathBuf], root: &Path) -> BTreeSet<String> {
    let keys = files.iter().map(|file| module_path_of(file, root));
    keys.filter(|key| key != "crate").collect()
}

fn gives(keys: &BTreeSet<String>, path: &[String]) -> bool {
    let by_stem = |stem: &str| {
        let mut found = keys.iter().filter(|key| bare_name(key) == Some(stem));
        found.next().filter(|_| found.next().is_none()).cloned()
    };
    crate::project::artifact::resolve_import_module(path, |key| keys.contains(key), by_stem)
        .is_some()
}
