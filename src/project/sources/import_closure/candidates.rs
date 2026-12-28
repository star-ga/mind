// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The files that an import can mean. The link step finds a module by the last word of its path,
//! in each package of the build, so each such file is an answer to an import of one word.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::dep_imports::Package;
use super::walked_targets;
use crate::project::artifact::{bare_name, resolve_import_module};
use crate::project::path_deps::DepRoot;
use crate::project::sources::is_reserved_root_stem;

/// The files by module path, and the module paths by file name.
pub(super) type Names<'a> = (
    &'a BTreeMap<String, Vec<usize>>,
    &'a BTreeMap<String, Vec<String>>,
);

/// The files of a build and the names that they have.
pub(super) struct Pool<'a> {
    pub(super) walked: &'a [PathBuf],
    /// The files of the root package come first in `walked`.
    pub(super) primary_len: usize,
    pub(super) included: &'a BTreeSet<usize>,
    by_key: &'a BTreeMap<String, Vec<usize>>,
    by_stem: &'a BTreeMap<String, Vec<String>>,
    /// The files of each last word of a module path.
    by_end: BTreeMap<&'a str, Vec<usize>>,
    /// The walk index of each file of a dependency.
    of_deps: BTreeMap<&'a PathBuf, usize>,
    pub(super) source_root: &'a Path,
    pub(super) deps: &'a [DepRoot],
}

/// The package of a file with an import: a path dependency, and the packages that it can mean.
pub(super) struct Owner<'a> {
    pub(super) dep: &'a DepRoot,
    /// Its own package comes first.
    pub(super) packages: Vec<Package<'a>>,
}

/// An import with more than one answer.
pub(super) struct Doubt<'i> {
    pub(super) import: &'i [String],
    /// The files that the build does not take for it.
    pub(super) others: Vec<usize>,
    /// The file that the build takes.
    pub(super) taken: Option<usize>,
    /// Those of the others that only the link step finds: it looks for functions.
    pub(super) linked: BTreeSet<usize>,
}

impl<'a> Pool<'a> {
    pub(super) fn new(
        walked: &'a [PathBuf],
        primary_len: usize,
        included: &'a BTreeSet<usize>,
        names: Names<'a>,
        source_root: &'a Path,
        deps: &'a [DepRoot],
    ) -> Self {
        let (by_key, by_stem) = names;
        let mut by_end = BTreeMap::<&str, Vec<usize>>::new();
        for (key, files) in by_key {
            if let Some(end) = bare_name(key) {
                by_end.entry(end).or_default().extend(files);
            }
        }
        Self {
            walked,
            primary_len,
            included,
            by_key,
            by_stem,
            by_end,
            of_deps: (primary_len..walked.len())
                .map(|at| (&walked[at], at))
                .collect(),
            source_root,
            deps,
        }
    }

    pub(super) fn global(&self, path: &[String]) -> &'a [usize] {
        walked_targets(path, self.by_key, self.by_stem)
    }

    /// The files whose module path ends with the one word of `import`. A module that has the word
    /// as its whole path is the only answer: then there are none.
    fn with_end(&self, import: &[String]) -> &[usize] {
        match import {
            [name] if !self.by_key.contains_key(&format!("crate.{name}")) => {
                self.by_end.get(name.as_str()).map_or(&[], Vec::as_slice)
            }
            _ => &[],
        }
    }

    /// The words of a whole module path in `import` whose file is a `mod.mind` or `lib.mind`.
    pub(super) fn folder_module(&self, import: &[String]) -> Option<String> {
        let path = import.join(".");
        let words = path.strip_prefix("crate.").unwrap_or(&path);
        let files = self.by_key.get(&format!("crate.{words}"))?;
        let stem = |at: &usize| self.walked[*at].file_stem().and_then(|stem| stem.to_str());
        let folder = files
            .iter()
            .all(|at| stem(at).is_some_and(is_reserved_root_stem));
        folder.then(|| words.to_string())
    }

    /// The link step finds a function by the path of its file, and the path of a folder module ends
    /// with `mod`. So for `import` it finds each file of the build whose path ends with its words.
    fn linked(&self, import: &[String]) -> BTreeSet<usize> {
        let Some(words) = self.folder_module(import) else {
            return BTreeSet::new();
        };
        let end = format!(".{words}");
        let whole = format!("crate{end}");
        let ends = |key: &str| key != whole && key.ends_with(&end);
        let keys = self.by_key.iter().filter(|(key, _)| ends(key));
        let files = keys.flat_map(|(_, files)| files).copied();
        files.filter(|at| self.included.contains(at)).collect()
    }

    /// The files of the root package that `path` names there. `crate` alone is no module.
    pub(super) fn own(&self, path: &[String]) -> Vec<usize> {
        let ours = |found: &[usize]| {
            let ours = found.iter().copied().filter(|&at| at < self.primary_len);
            ours.collect::<Vec<_>>()
        };
        let files = |key: &str| self.by_key.get(key).map(|at| ours(at)).unwrap_or_default();
        let has = |key: &str| key != "crate" && !files(key).is_empty();
        match resolve_import_module(path, has, |_| None) {
            Some(key) => files(&key),
            None => match path {
                [name] => ours(self.by_end.get(name.as_str()).map_or(&[], Vec::as_slice)),
                _ => Vec::new(),
            },
        }
    }

    /// The files of each module with the file name `stem`.
    fn of_stem(&self, stem: &str) -> Vec<usize> {
        let keys = self.by_stem.get(stem).into_iter().flatten();
        let files = keys.filter_map(|key| self.by_key.get(key));
        files.flatten().copied().collect()
    }

    /// The files that `import` names in the package of a dependency, or in one that it declares.
    fn of_owner(&self, owner: &Owner<'_>, import: &[String]) -> Vec<usize> {
        let mut found = owner.packages.iter().map(|package| package.named(import));
        let files = found.find(|files| !files.is_empty()).unwrap_or_default();
        let at = |file| self.of_deps.get(file).copied();
        files.into_iter().filter_map(at).collect()
    }

    /// The answers to an import of a file of the root package, or of the dependency `owner`.
    pub(super) fn doubt<'i>(
        &self,
        owner: Option<&Owner<'_>>,
        import: &'i [String],
    ) -> Option<Doubt<'i>> {
        if import.first().is_none_or(|first| first == "std") {
            return None;
        }
        let taken = self.global(import).first().copied();
        let ends = self.with_end(import).iter().copied();
        let in_build: Vec<usize> = ends.filter(|at| self.included.contains(at)).collect();
        let mut others = match (owner, taken) {
            (Some(owner), _) => self.of_owner(owner, import),
            (None, Some(at)) if at < self.primary_len => Vec::new(),
            // With no file of the build behind it, the import gives no value.
            (None, None) if in_build.is_empty() => Vec::new(),
            (None, _) => self.own(import),
        };
        if let ([name], None) = (import, taken) {
            if owner.is_none() || !others.is_empty() {
                others.extend(self.of_stem(name));
            }
        }
        others.extend(in_build);
        let mut linked = self.linked(import);
        linked.retain(|at| !others.contains(at));
        others.extend(&linked);
        others.retain(|&at| Some(at) != taken);
        if others.len() + usize::from(taken.is_some()) < 2 {
            return None;
        }
        // Two names of one file are one file.
        let real = |at: usize| self.walked[at].canonicalize().ok();
        let mut files: BTreeSet<_> = taken.into_iter().map(real).collect();
        others.sort_unstable();
        others.retain(|&at| files.insert(real(at)));
        (files.len() > 1).then_some(Doubt {
            import,
            others,
            taken,
            linked,
        })
    }
}
