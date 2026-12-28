// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An import that two files can answer, in the root package and in a path dependency.
//!
//! A module of the root package may be imported by its file name or with an item behind it. A
//! file of a dependency whose whole module path is that word goes first in the table of names, so
//! the build would take it without a word. Two files of one name in different folders are the
//! other case: the import names neither. So do two modules whose paths end with that word. The
//! project is refused when a name that it reads tells the two files apart.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;

use super::candidates::{Doubt, Owner, Pool};
use super::dep_copy::{closed_items, functions_of, same_code, same_module};
use super::dep_imports::{Package, given_by, packages_of};
use super::readers::{Case, Read, Readers};
use super::std_modules::pub_names;
use super::{declared_imports, module_path_of, segments};
use crate::project::path_deps::DepRoot;
use crate::project::sources::canonical_project_root;
use crate::project::sources::module_names::TwoFiles;

impl Pool<'_> {
    /// The file at `start` and each file that its imports lead to: the build reads a name behind
    /// all of them.
    fn behind(&self, start: impl IntoIterator<Item = usize>) -> BTreeSet<usize> {
        let mut pending: Vec<usize> = start.into_iter().collect();
        let mut seen = BTreeSet::new();
        while let Some(at) = pending.pop() {
            if seen.insert(at) {
                let text = fs::read_to_string(&self.walked[at]).unwrap_or_default();
                for path in declared_imports(&text) {
                    pending.extend(self.next(at, &path));
                }
            }
        }
        seen
    }

    /// The files that the import `path` of the file at `at` names.
    fn next(&self, at: usize, path: &[String]) -> Vec<usize> {
        if at < self.primary_len && path[0] != "std" {
            let own = self.own(path);
            if !own.is_empty() {
                return own;
            }
        }
        self.global(path).to_vec()
    }

    /// The names of the file at `start`, and those of the files behind it that `known` does not
    /// have.
    fn gives(&self, start: usize, known: &BTreeSet<usize>) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        let mut files = self.behind([start]);
        files.retain(|at| *at == start || !known.contains(at));
        for at in files {
            let (own, passes_on) = given_by(&self.walked[at]);
            names.extend(own);
            if passes_on {
                let text = fs::read_to_string(&self.walked[at]).unwrap_or_default();
                for path in declared_imports(&text) {
                    let module = path.get(1).filter(|_| path[0] == "std");
                    names.extend(module.map(|name| pub_names(name)).unwrap_or_default());
                }
            }
        }
        names
    }

    /// The functions of the file at `other` that another file of `behind_taken` declares too.
    fn functions_beside(&self, other: usize, behind_taken: &BTreeSet<usize>) -> BTreeSet<String> {
        let files = behind_taken.iter().filter(|&&at| at != other);
        let taken = files.flat_map(|&at| functions_of(&self.walked[at]));
        let taken: BTreeSet<String> = taken.collect();
        let mut names = functions_of(&self.walked[other]);
        names.retain(|name| taken.contains(name));
        names
    }

    /// Which names tell the answers of `doubt` apart? One that a single file has says its file when
    /// the build has it, and one with the same code in each file that has it says none.
    fn apart(&self, doubt: &Doubt<'_>) -> impl Fn(&String) -> bool + use<> {
        let answers = doubt.taken.iter().chain(&doubt.others);
        let answers: Vec<_> = answers
            .map(|&at| {
                let names = self.gives(at, &BTreeSet::new());
                let items = closed_items(&self.walked[at]);
                (self.included.contains(&at), names, items)
            })
            .collect();
        move |name| {
            let having = answers.iter().filter(|(_, names, _)| names.contains(name));
            let having: Vec<_> = having.collect();
            let code = |at: usize| having[at].2.get(name);
            let one = |at: usize| match (code(0), code(at)) {
                (Some(first), Some(other)) => same_code(first, other),
                _ => false,
            };
            !(having.iter().any(|(in_build, ..)| *in_build) && (1..having.len()).all(one))
        }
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

    fn refusal(&self, case: &Found<'_>, other: usize, read: &Read) -> anyhow::Error {
        let (doubt, owner) = (&case.doubt, case.owner);
        let import = doubt.import.join(".");
        let shown = |at: usize| self.walked[at].display();
        let of_dep = |at: usize| {
            let mut deps = self.deps.iter().filter(|_| at >= self.primary_len);
            let dep = deps.find(|dep| self.walked[at].starts_with(&dep.root));
            dep.map(|dep| dep.name.as_str())
        };
        let mut second = doubt.taken.iter().chain(&doubt.others);
        let second = second.find(|&&at| at != other).copied().unwrap_or(other);
        let two = [other.min(second), other.max(second)];
        let mine = |at: usize| of_dep(at) == owner.map(|owner| owner.dep.name.as_str());
        let which = match doubt.taken {
            Some(taken) if mine(other) && !mine(taken) => format!(
                "in its own package that is {}, but this build would take {}{}",
                shown(other),
                shown(taken),
                of_dep(taken).map_or(String::new(), |name| format!(
                    " of path dependency `{name}`"
                ))
            ),
            _ => format!(
                "two files have that name, {} and {}",
                shown(two[0]),
                shown(two[1])
            ),
        };
        // A dependency names its own file, and two files of one name cannot both be in the build.
        let stem = |at: usize| self.walked[at].file_stem();
        let says = |at: usize| owner.is_none() || (mine(at) && stem(two[0]) != stem(two[1]));
        // The path of a folder module does not reach its functions here.
        let said = |at: usize| Some(at) == doubt.taken && doubt.linked.contains(&other);
        let ways = two.iter().filter(|&&at| says(at) && !said(at));
        let ways = ways.filter_map(|&at| {
            let path = self.whole_path(at)?;
            Some(format!("`import {path};` for {}, or ", shown(at)))
        });
        let ways: String = ways.collect();
        let write = if ways.is_empty() { "" } else { "write " };
        let name = &read.name;
        let does = match &read.method {
            Some(method) => format!(
                "calls a method `{method}`, which may mean the function `{name}` of one of the two files"
            ),
            None => format!("reads `{name}`"),
        };
        TwoFiles::error(format!(
            "{}{} imports `{import}`: {which}. The program {does}, and nothing says which \
             file gives it: {write}{ways}rename one of the two files",
            case.file.display(),
            owner.map_or(String::new(), |owner| format!(
                " of path dependency `{}`",
                owner.dep.name
            )),
        ))
    }
}

/// An import with two answers in `file`, of the root package or of `owner`.
struct Found<'f> {
    file: &'f PathBuf,
    owner: Option<&'f Owner<'f>>,
    doubt: Doubt<'f>,
}

/// Files with the imports that each of them has.
pub(super) type Written = Vec<(PathBuf, Vec<Vec<String>>)>;

/// Refuse an import of the root package that two files can answer. `imports` holds the imports of
/// each file of the package that the build reads, in the order of the files.
pub(super) fn check(pool: &Pool<'_>, root: &Path, imports: &Written) -> Result<()> {
    check_of(pool, root, imports, &[])
}

/// The same for the files of the path dependencies.
pub(super) fn check_deps(pool: &Pool<'_>, root: &Path, imports: &Written) -> Result<()> {
    if imports.is_empty() {
        return Ok(());
    }
    let real = canonical_project_root(root)?;
    let owners = pool.deps.iter().map(|dep| Owner {
        dep,
        packages: packages_of(&real, dep, pool.deps),
    });
    check_of(pool, root, imports, &owners.collect::<Vec<_>>())
}

fn check_of(pool: &Pool<'_>, root: &Path, imports: &Written, owners: &[Owner<'_>]) -> Result<()> {
    let doubts = imports.iter().flat_map(|(file, paths)| {
        let mut owners = owners.iter();
        let owner = owners.find(|owner| file.starts_with(&owner.dep.root));
        let found = paths.iter().filter_map(move |path| pool.doubt(owner, path));
        found.map(move |doubt| Found { file, owner, doubt })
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
    for found in doubts {
        let Found { file, owner, doubt } = &found;
        let Some(at) = readers.of(file) else {
            continue;
        };
        let taken = doubt.taken.map(|at| &pool.walked[at]);
        let behind_taken = pool.behind(doubt.taken);
        let start = imports_beside(imports, file, doubt.import);
        let from = pool.walked.iter().position(|one| one == *file).unwrap_or(0);
        let beside = pool.behind(start.flat_map(|path| pool.next(from, path)));
        let own = owner.map_or(&packages[0], |owner| &owner.packages[0]);
        let apart = pool.apart(doubt);
        for &other in &doubt.others {
            // With one code no value can be another one.
            if taken.is_some_and(|taken| same_module(taken, &pool.walked[other], own)) {
                continue;
            }
            let rest = doubt.taken.map_or(&doubt.others[..], |_| &[]).iter();
            let rest = rest.filter(|&&at| at != other).map(|&at| &pool.walked[at]);
            let foreign = taken
                .into_iter()
                .chain(rest)
                .flat_map(|file| given_by(file).0);
            let foreign: BTreeSet<String> = foreign.collect();
            let mut names = pool.gives(other, &behind_taken);
            let mut bare = pool.gives(other, &behind_taken.union(&beside).copied().collect());
            if doubt.linked.contains(&other) {
                names = pool.functions_beside(other, &behind_taken);
            }
            names.retain(&apart);
            bare.retain(|name| names.contains(name));
            let case = Case {
                at,
                import: doubt.import,
                taken: doubt.taken,
                both: &names.intersection(&foreign).collect(),
                names: &names,
                bare: &bare,
            };
            if let Some(read) = readers.read(&case) {
                return Err(pool.refusal(&found, other, &read));
            }
        }
    }
    Ok(())
}

/// The other imports of `file`.
fn imports_beside<'i>(
    imports: &'i Written,
    file: &PathBuf,
    import: &'i [String],
) -> impl Iterator<Item = &'i Vec<String>> {
    let of_file = imports.iter().find(|(one, _)| one == file);
    let paths = of_file.into_iter().flat_map(|(_, paths)| paths);
    paths.filter(move |path| path.as_slice() != import)
}
