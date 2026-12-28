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
use super::dep_given::Given;
use super::dep_imports::{Package, declared, given_by, names_in};
use super::std_modules::pub_names;
use super::{declared_imports, module_path_of, segments, walked_targets};
use crate::ast::Node;
use crate::project::path_deps::DepRoot;
use crate::project::sources::free_names::free_names;
use crate::project::sources::module_names::TwoFiles;
use crate::type_checker::nerve_walk;

/// The files of a build and the names that they have.
pub(super) struct Pool<'a> {
    pub(super) walked: &'a [PathBuf],
    /// The files of the root package come first in `walked`.
    pub(super) primary_len: usize,
    pub(super) included: &'a BTreeSet<usize>,
    pub(super) by_key: &'a BTreeMap<String, Vec<usize>>,
    pub(super) by_stem: &'a BTreeMap<String, Vec<usize>>,
    pub(super) source_root: &'a Path,
    pub(super) deps: &'a [DepRoot],
}

/// An import with more than one answer.
struct Doubt<'i> {
    import: &'i [String],
    /// The files that the build does not take for it.
    others: Vec<usize>,
    /// The file of a dependency that the build takes.
    taken: Option<usize>,
}

impl Pool<'_> {
    fn global(&self, path: &[String]) -> &[usize] {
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
            None if path.len() == 1 => self.by_stem.get(&path[0]).map(ours).unwrap_or_default(),
            None => Vec::new(),
        }
    }

    fn doubt<'i>(&self, import: &'i [String]) -> Option<Doubt<'i>> {
        if import.first().is_none_or(|first| first == "std") {
            return None;
        }
        let taken = self.global(import).first().copied();
        let others = match taken {
            Some(at) if at < self.primary_len => return None,
            Some(_) => self.own(import),
            None if import.len() == 1 => {
                // Two names of one file are one file.
                let mut files = BTreeSet::new();
                let mut found = self.by_stem.get(&import[0]).cloned()?;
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

    /// Does `path` mean the file at `at`, which gives `names`? A path that goes on behind the
    /// module names an item of it.
    fn means(&self, path: &[String], at: usize, names: &BTreeSet<String>) -> bool {
        let key = module_path_of(&self.walked[at], self.source_root);
        let behind = key.split('.').count() - usize::from(path[0] != "crate");
        path.get(behind).is_none_or(|item| names.contains(item))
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
            Some(taken) => {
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
            None => format!(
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

/// The name of `names` that the file with the text `text` takes from `import`: it reads the name
/// or calls it as a method of `methods`, does not declare it, and no other import of it gives it.
/// A file that does not have the import (`None`) reads a name of another file bare.
fn read_of(
    text: &str,
    import: Option<&str>,
    names: &BTreeSet<String>,
    methods: &BTreeSet<&String>,
    given: impl Fn(&[Node]) -> Given,
) -> Option<String> {
    // A file that does not parse reads nothing: the build reports it.
    let module = crate::parser::parse(text).ok()?;
    let mut here = BTreeSet::new();
    declared(&module.items, &mut here);
    let given = given(&module.items);
    let mut reads = free_names(&module);
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            if let Node::MethodCall { method, .. } = node {
                // `p.rank()` calls the function `pair_rank`.
                let end = format!("_{method}");
                let called = methods.iter().filter(|name| name.ends_with(&end));
                reads.extend(called.map(|name| (None, name.as_str())));
            }
        });
    }
    let taken = reads.into_iter().find(|&(owner, name)| {
        names.contains(name)
            && (owner.is_none() || import.is_some())
            && (owner.is_some() || !here.contains(name))
            && !given.beside(import, owner, name)
    });
    taken.map(|(_, name)| name.to_string())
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
    let given = |items: &[Node]| {
        Given::of(items, &packages, pool.walked, &|path: &[String]| {
            pool.global(path)
        })
    };
    let members = pool.included.range(..pool.primary_len);
    let members: Vec<&PathBuf> = members.map(|&at| &pool.walked[at]).collect();
    let text = |file: &Path| fs::read_to_string(file).unwrap_or_default();
    for (file, doubt) in doubts {
        let import = doubt.import.join(".");
        for &other in &doubt.others {
            let names = pool.gives(other);
            let foreign = doubt.taken.map(|at| given_by(&pool.walked[at]).0);
            let foreign = foreign.unwrap_or_default();
            if let Some(taken) = doubt.taken {
                // With one code no value can be another one.
                let same = same_module(&pool.walked[taken], &pool.walked[other], &packages[0]);
                if same || !pool.means(doubt.import, other, &names) {
                    continue;
                }
            }
            let both: BTreeSet<&String> = names.intersection(&foreign).collect();
            if let Some(name) = read_of(&text(file), Some(&import), &names, &both, given) {
                return Err(pool.refusal(file, &doubt, other, &name));
            }
            // A file beside it may read a name of the dependency with no import of its own.
            let known = names_in(members.iter().copied());
            let bare: BTreeSet<String> = both
                .iter()
                .filter(|name| !known.contains(**name))
                .map(|name| name.to_string())
                .collect();
            for beside in members.iter().filter(|beside| **beside != file) {
                if let Some(name) = read_of(&text(beside), None, &bare, &both, given) {
                    return Err(pool.refusal(file, &doubt, other, &name));
                }
            }
        }
    }
    Ok(())
}
