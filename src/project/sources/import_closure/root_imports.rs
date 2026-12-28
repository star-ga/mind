// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An import of the root package that two files can answer.
//!
//! A module of the root package may be imported by its file name or with an item behind it. A
//! file of a dependency whose whole module path is that word goes first in the table of names, so
//! the build would take it without a word. Two files of one name in different folders are the
//! other case: the import names neither. The project is refused when a name that it reads tells
//! the two files apart.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;

use super::dep_copy::same_module;
use super::dep_imports::{Package, given_by};
use super::readers::{Case, Readers};
use super::std_modules::pub_names;
use super::{declared_imports, module_path_of, segments, walked_targets};
use crate::project::artifact::bare_name;
use crate::project::path_deps::DepRoot;
use crate::project::sources::module_names::TwoFiles;

/// The files of a build and the names that they have.
pub(super) struct Pool<'a> {
    pub(super) walked: &'a [PathBuf],
    /// The files of the root package come first in `walked`.
    pub(super) primary_len: usize,
    pub(super) included: &'a BTreeSet<usize>,
    pub(super) by_key: &'a BTreeMap<String, Vec<usize>>,
    pub(super) by_stem: &'a BTreeMap<String, Vec<String>>,
    pub(super) source_root: &'a Path,
    pub(super) deps: &'a [DepRoot],
}

/// An import with more than one answer.
struct Doubt<'i> {
    import: &'i [String],
    /// The files that the build does not take for it.
    others: Vec<usize>,
    /// The file that the build takes.
    taken: Option<usize>,
}

impl Pool<'_> {
    pub(super) fn global(&self, path: &[String]) -> &[usize] {
        walked_targets(path, self.by_key, self.by_stem)
    }

    /// The files of the root package that `path` names there. `crate` alone is no module.
    fn own(&self, path: &[String]) -> Vec<usize> {
        let ours = |found: &Vec<usize>| {
            let ours = found.iter().copied().filter(|&at| at < self.primary_len);
            ours.collect::<Vec<_>>()
        };
        let files = |key: &str| self.by_key.get(key).map(ours).unwrap_or_default();
        let has = |key: &str| key != "crate" && !files(key).is_empty();
        match crate::project::artifact::resolve_import_module(path, has, |_| None) {
            Some(key) => files(&key),
            None if path.len() == 1 => ours(&self.of_stem(&path[0])),
            None => Vec::new(),
        }
    }

    /// The files of each module with the file name `stem`.
    fn of_stem(&self, stem: &str) -> Vec<usize> {
        let keys = self.by_stem.get(stem).into_iter().flatten();
        let files = keys.filter_map(|key| self.by_key.get(key));
        files.flatten().copied().collect()
    }

    /// The other files of the build whose module path ends with the one word of `import`, when the
    /// build finds `taken` by its file name.
    fn same_end(&self, import: &[String], taken: usize) -> Vec<usize> {
        let [name] = import else {
            return Vec::new();
        };
        let key = |at: usize| module_path_of(&self.walked[at], self.source_root);
        if key(taken) == format!("crate.{name}") {
            return Vec::new();
        }
        let ours = self.included.range(..self.primary_len).copied();
        ours.filter(|&at| at != taken && bare_name(&key(at)) == Some(name.as_str()))
            .collect()
    }

    fn doubt<'i>(&self, import: &'i [String]) -> Option<Doubt<'i>> {
        if import.first().is_none_or(|first| first == "std") {
            return None;
        }
        let taken = self.global(import).first().copied();
        let others = match taken {
            Some(at) if at < self.primary_len => self.same_end(import, at),
            Some(_) => self.own(import),
            None if import.len() == 1 => {
                // Two names of one file are one file.
                let mut files = BTreeSet::new();
                let mut found = self.of_stem(&import[0]);
                found.retain(|&at| files.insert(self.walked[at].canonicalize().ok()));
                found
            }
            None => return None,
        };
        let enough = others.len() + usize::from(taken.is_some()) > 1;
        enough.then_some(Doubt {
            import,
            others,
            taken,
        })
    }

    /// The names that the file at `start` gives an import. Of the root package also those of each
    /// file outside the build that it imports: the program would read them behind it.
    fn gives(&self, start: usize) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        let mut seen = BTreeSet::from([start]);
        let mut pending = vec![start];
        while let Some(at) = pending.pop() {
            let (own, passes_on) = given_by(&self.walked[at]);
            names.extend(own);
            if at >= self.primary_len {
                continue;
            }
            let text = fs::read_to_string(&self.walked[at]).unwrap_or_default();
            for path in declared_imports(&text) {
                if path[0] == "std" {
                    let module = path.get(1).filter(|_| passes_on);
                    names.extend(module.map(|name| pub_names(name)).unwrap_or_default());
                    continue;
                }
                let next = self.own(&path).into_iter();
                pending.extend(next.filter(|at| !self.included.contains(at) && seen.insert(*at)));
            }
        }
        names
    }

    /// The import that means the file at `at` and no other one.
    fn whole_path(&self, at: usize) -> Option<String> {
        let file = &self.walked[at];
        let dep = self.deps.iter().find(|dep| file.starts_with(&dep.root));
        let dep = dep.filter(|_| at >= self.primary_len);
        let key = module_path_of(file, dep.map_or(self.source_root, |dep| &dep.root));
        if dep.is_some() {
            return self.own(&segments(&key)).is_empty().then_some(key);
        }
        let short = key.strip_prefix("crate.").unwrap_or(&key);
        Some(if short.starts_with("std.") {
            key.clone()
        } else {
            short.to_string()
        })
    }

    fn refusal(&self, file: &Path, doubt: &Doubt<'_>, other: usize, name: &str) -> anyhow::Error {
        let import = doubt.import.join(".");
        let shown = |at: usize| self.walked[at].display();
        let mut second = doubt.taken.iter().chain(&doubt.others);
        let second = second.find(|&&at| at != other).copied().unwrap_or(other);
        let two = [other.min(second), other.max(second)];
        let which = match doubt.taken {
            Some(taken) if taken >= self.primary_len => {
                let mut deps = self.deps.iter();
                let dep = deps.find(|dep| self.walked[taken].starts_with(&dep.root));
                format!(
                    "in its own package that is {}, but this build would take {} of path \
                     dependency `{}`",
                    shown(other),
                    shown(taken),
                    dep.map_or("", |dep| dep.name.as_str())
                )
            }
            _ => format!(
                "two files have that name, {} and {}",
                shown(two[0]),
                shown(two[1])
            ),
        };
        let ways = two.iter().filter_map(|&at| {
            let path = self.whole_path(at)?;
            Some(format!("`import {path};` for {}", shown(at)))
        });
        let ways: Vec<String> = ways.collect();
        TwoFiles::error(format!(
            "{} imports `{import}`: {which}. The program reads `{name}`, and nothing says which \
             file gives it: write {}, or rename one of the two files",
            file.display(),
            ways.join(" or ")
        ))
    }
}

/// Refuse an import of the root package that two files can answer. `imports` holds the imports of
/// each file of the package that the build reads, in the order of the files.
pub(super) fn check(
    pool: &Pool<'_>,
    root: &Path,
    imports: &[(PathBuf, Vec<Vec<String>>)],
) -> Result<()> {
    let doubts = imports.iter().flat_map(|(file, paths)| {
        let found = paths.iter().filter_map(|path| pool.doubt(path));
        found.map(move |doubt| (file, doubt))
    });
    let doubts: Vec<_> = doubts.collect();
    if doubts.is_empty() {
        return Ok(());
    }
    let package = DepRoot {
        name: String::new(),
        dir: root.to_path_buf(),
        root: pool.source_root.to_path_buf(),
        files: pool.walked[..pool.primary_len].to_vec(),
        manifest: Vec::new(),
    };
    let packages: Vec<Package<'_>> = std::iter::once(&package)
        .chain(pool.deps)
        .map(Package::new)
        .collect();
    let readers = Readers::new(pool, imports.iter().map(|(file, _)| file), &packages);
    for (file, doubt) in doubts {
        let Some(at) = readers.of(file) else {
            continue;
        };
        let taken = doubt.taken.map(|at| &pool.walked[at]);
        let foreign = taken.map(|file| given_by(file).0).unwrap_or_default();
        for &other in &doubt.others {
            // With one code no value can be another one.
            if taken.is_some_and(|taken| same_module(taken, &pool.walked[other], &packages[0])) {
                continue;
            }
            let names = pool.gives(other);
            let case = Case {
                at,
                import: doubt.import,
                taken: doubt.taken,
                both: &names.intersection(&foreign).collect(),
                names: &names,
            };
            if let Some(name) = readers.read(&case) {
                return Err(pool.refusal(file, &doubt, other, &name));
            }
        }
    }
    Ok(())
}
