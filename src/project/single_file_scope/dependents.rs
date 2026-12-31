// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The own scope of a file, for a check of several files.
//!
//! `mindc check <folder>` checks its files against one table of these files. No module of a path
//! dependency is in it, so a good call to one is an error there, and a check of the file alone
//! finds none. The caller asks here for a file that has an error.
//!
//! That table has no module of its own for a file either: where two files declare a type of one
//! name, it gives the file that imports the other one the type of the import, and `core.index(3)`
//! of a module `app.core` got the result of the `index` of std.
//!
//! The modules of the dependencies do not join the shared table. There a call with no import
//! would be good, which a build refuses, and a function that a file of the folder and a
//! dependency both have would be no function for a file that is clean today.
//!
//! A package is read one time, and its files share their tables where they are the same
//! (`super::tables`).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::project::artifact::below_target;
use crate::project::one_read;
use crate::project::path_deps::{DepRoot, SourceRoots, package_sources};
use crate::project::sources::canonical_project_root;
use crate::project::{DEFAULT_TARGET_BLOCK, build_lock, find_project_root_for_file_checked};

use super::{
    ProjectScope, ProjectTableGuard, ReadSource, capture_scope, install_for_check,
    local_import_segments, source_set, tables::Kept,
};

/// The installed scope that a check of one file has.
pub struct OwnScope {
    _installed: ProjectTableGuard,
    /// A project holds the file together with those beside it.
    pub of_package: bool,
}

/// The packages of one run, by root, each read one time. `None` for one that a check of a file
/// refuses, for example for its `Mind.lock`.
#[derive(Default)]
pub struct Dependents(BTreeMap<PathBuf, Option<Package>>);

impl Dependents {
    /// Install the scope that a check of `path` alone has. `None` when there is no such scope: the
    /// findings of the caller stay. With no project a file is a program of its own when it imports no
    /// file, and a function of the file beside it means nothing in it.
    pub fn own_scope(&mut self, path: &Path, source: &str) -> Option<OwnScope> {
        let alone = || install_for_check(&[(path.to_path_buf(), source.to_string())], true).ok();
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let root = build_lock::governing_root(|| find_project_root_for_file_checked(dir));
        let package = root.ok().flatten().and_then(|root| {
            let read = |root: &PathBuf| Package::read(root).ok();
            self.0.entry(root).or_insert_with_key(read).as_ref()
        });
        let installed = match package {
            Some(package) => match package.member(&path.canonicalize().ok()?, source) {
                Some(own) => package.scope(own).ok()?.install_with_names(),
                None => alone()?,
            },
            None if imports_nothing(path, source) => alone()?,
            None => return None,
        };
        Some(OwnScope {
            _installed: installed,
            of_package: package.is_some(),
        })
    }
}

/// Whether `source` imports no file of its project. In a folder it sees each function of the files
/// beside it, as in a build of the project; alone it sees none of them.
pub fn imports_nothing(path: &Path, source: &str) -> bool {
    local_import_segments(&one_read::source(path, source).parsed.imports).is_empty()
}

/// The scope of the project that holds `path`, a file that imports no file, where another file of
/// the project writes a function with one of `names`. A test run of such a file asks for no project
/// else, and without such a function nothing is parsed here.
pub(crate) fn project_beside(
    path: &Path,
    source: &str,
    names: &BTreeSet<&str>,
) -> Option<ProjectScope> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let root = build_lock::governing_root(|| find_project_root_for_file_checked(dir)).ok()??;
    let root = canonical_project_root(&root).ok()?;
    let own = path.canonicalize().ok()?;
    let (files, ..) = source_set(&root, DEFAULT_TARGET_BLOCK, None).ok()?;
    let writes = |file: &PathBuf| {
        let text = std::fs::read_to_string(file).unwrap_or_default();
        names
            .iter()
            .any(|name| text.contains(&format!("fn {name}")))
    };
    if !files.iter().any(|file| *file != own && writes(file)) {
        return None;
    }
    let package = Package::read(&root).ok()?;
    let mut sources = package.sources.iter();
    let own = sources.find(|file| file.path == own && *file.source == *source)?;
    package.scope(own).ok()
}

struct Package {
    sources: Vec<ReadSource>,
    source_root: PathBuf,
    deps: Vec<DepRoot>,
    /// How many files of the package and of its dependencies have this name.
    stems: BTreeMap<OsString, usize>,
    tables: Kept,
}

impl Package {
    fn read(root: &Path) -> Result<Self> {
        let root = canonical_project_root(root)?;
        let (files, source_root, deps) = source_set(&root, DEFAULT_TARGET_BLOCK, None)?;
        let roots = SourceRoots::new(&source_root, &deps);
        let of_deps = deps.iter().flat_map(|dep| &dep.files);
        let (_, walked) = package_sources(&root)?;
        let mut stems = BTreeMap::<OsString, usize>::new();
        for file in of_deps
            .filter(|file| roots.key(file) != "crate")
            .chain(&walked)
            .filter(|file| {
                let mut roots = deps.iter().map(|dep| &dep.root).chain([&source_root]);
                !roots.any(|root| below_target(file, root))
            })
        {
            *stems.entry(stem(file)).or_default() += 1;
        }
        let sources = files
            .iter()
            .map(|path| -> Result<_> { Ok(ReadSource::new(path, one_read::read(path)?)) })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            sources,
            source_root,
            deps,
            stems,
            tables: Kept::default(),
        })
    }

    /// The source of `path`, when a check of it alone reads this source set. A file with no local
    /// import has no project, and next to a file with the same name an import by name differs.
    fn member(&self, path: &Path, text: &str) -> Option<&ReadSource> {
        self.sources.iter().find(|own| {
            own.path == path
                && *own.source == *text
                && own.module().is_some()
                && !local_import_segments(own.imports()).is_empty()
                && self.stems.get(&stem(path)).is_none_or(|count| *count == 1)
        })
    }

    fn scope(&self, own: &ReadSource) -> Result<ProjectScope> {
        let module = own.module().cloned().context("the file does not parse")?;
        let others = self.sources.iter().filter(|other| other.path != own.path);
        capture_scope(
            &own.path,
            &own.source,
            module,
            own.imports().to_vec(),
            others.cloned(),
            &SourceRoots::new(&self.source_root, &self.deps),
            Some(&self.tables),
        )
    }
}

fn stem(path: &Path) -> OsString {
    path.file_stem().unwrap_or_default().to_os_string()
}
