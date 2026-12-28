// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The files of a build that read a name of an import with two answers: the file that has the
//! import, a file that reaches it through another module, and a file that reads the name bare.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::candidates::Pool;
use super::dep_given::{Given, names_given};
use super::dep_imports::{Package, declared, names_in};
use super::segments;
use super::std_modules::pub_names;
use crate::ast::{Module, Node};
use crate::project::artifact::resolve_import_module;
use crate::project::sources::free_names::free_names;
use crate::project::sources::module_path_of;
use crate::type_checker::nerve_walk;

/// A file of the build, or one that is analysed beside it.
pub(super) struct Reader {
    file: PathBuf,
    /// `None` for a file that does not parse: it reads nothing, and the build reports it.
    module: Option<Module>,
    given: Given,
    /// The names that the file itself shows to an import.
    shown: BTreeSet<String>,
    /// Each import, and whether it is a `pub import`.
    imports: Vec<(Vec<String>, bool)>,
    of_root: bool,
}

/// An import with two answers, seen from the files that read it.
pub(super) struct Case<'c> {
    /// The reader that has the import.
    pub(super) at: usize,
    pub(super) import: &'c [String],
    /// The walk index of the file that the build takes.
    pub(super) taken: Option<usize>,
    /// The names that the other file gives.
    pub(super) names: &'c BTreeSet<String>,
    /// Those of them that no other import of the file with the import leads to.
    pub(super) bare: &'c BTreeSet<String>,
    /// Those of them that the file which the build takes has too, or any other one if it takes none.
    pub(super) both: &'c BTreeSet<&'c String>,
}

/// A name that a file takes from the import.
pub(super) struct Read {
    pub(super) name: String,
    /// The method whose call can mean the function `name`, which no file reads as a name.
    pub(super) method: Option<String>,
}

/// What stands behind an import: the import with two answers, and another file with the name.
#[derive(Default)]
struct Behind {
    case: bool,
    other: bool,
}

pub(super) struct Readers<'a> {
    pool: &'a Pool<'a>,
    list: Vec<Reader>,
    /// The reader of a walked file.
    by_index: BTreeMap<usize, usize>,
    /// The readers that the walk does not list, as a module of the `tests` folder.
    by_key: BTreeMap<String, usize>,
    /// The names that the files of the root package declare.
    known: BTreeSet<String>,
}

fn canonical(file: &Path) -> PathBuf {
    file.canonicalize().unwrap_or_else(|_| file.to_path_buf())
}

fn imports_of(items: &[Node]) -> Vec<(Vec<String>, bool)> {
    let mut imports = Vec::new();
    for item in items {
        nerve_walk::walk(item, &mut |node| {
            if let Node::Import { path, public, .. } = node {
                imports.push((path.clone(), *public));
            }
        });
    }
    imports
}

impl<'a> Readers<'a> {
    /// The files `written`, which have a text, and the files that the build includes.
    pub(super) fn new<'f>(
        pool: &'a Pool<'a>,
        written: impl Iterator<Item = &'f PathBuf>,
        packages: &[Package<'_>],
    ) -> Self {
        let walked = pool.included.iter().map(|&at| (Some(at), &pool.walked[at]));
        let mut readers = Self {
            pool,
            list: Vec::new(),
            by_index: BTreeMap::new(),
            by_key: BTreeMap::new(),
            known: names_in(
                pool.included
                    .range(..pool.primary_len)
                    .map(|&at| &pool.walked[at]),
            ),
        };
        for (index, file) in walked.chain(written.map(|file| (None, file))) {
            // A link and its target are two modules, and the walk has each of them.
            let own = index.map_or_else(|| canonical(file), |_| file.clone());
            if index.is_none() && readers.list.iter().any(|reader| reader.file == own) {
                continue;
            }
            let at = readers.list.len();
            match index {
                Some(index) => readers.by_index.insert(index, at),
                None => {
                    let key = module_path_of(&own, pool.source_root);
                    readers.by_key.insert(key, at)
                }
            };
            let of_root = index.is_none_or(|index| index < pool.primary_len);
            let mut deps = pool.deps.iter();
            let dep = deps.position(|dep| !of_root && own.starts_with(&dep.root));
            // Its own package decides first what a file of a dependency means.
            let packages = dep.map(|at| &packages[at + 1]).into_iter().chain(packages);
            readers.list.push(Reader::new(pool, own, packages, of_root));
        }
        readers
    }

    /// The reader of `file`, in any spelling of its path.
    pub(super) fn of(&self, file: &Path) -> Option<usize> {
        let find = |file: &Path| self.list.iter().position(|reader| reader.file == file);
        find(file).or_else(|| find(&canonical(file)))
    }

    /// The files that `path` names.
    fn targets(&self, path: &[String]) -> Vec<usize> {
        let walked = self.pool.global(path).iter();
        let mut found: Vec<usize> = walked
            .filter_map(|at| self.by_index.get(at).copied())
            .collect();
        if found.is_empty() {
            let key = resolve_import_module(path, |key| self.by_key.contains_key(key), |_| None);
            found.extend(key.and_then(|key| self.by_key.get(&key)));
        }
        found
    }

    /// What gives `name` behind the files `start`. A file that shows the name itself ends the way.
    fn behind(&self, case: &Case<'_>, start: Vec<usize>, name: &str, public: bool) -> Behind {
        let mut behind = Behind::default();
        let mut seen = BTreeSet::new();
        let mut pending = start;
        while let Some(at) = pending.pop() {
            if !seen.insert(at) {
                continue;
            }
            let reader = &self.list[at];
            if reader.shown.contains(name) {
                behind.other = true;
                continue;
            }
            for (path, passes_on) in &reader.imports {
                if public && !passes_on {
                    continue;
                }
                if at == case.at && path == case.import {
                    behind.case = true;
                } else if path.first().is_some_and(|first| first == "std") {
                    let names = path.get(1).map(|module| pub_names(module));
                    behind.other |= names.is_some_and(|names| names.contains(name));
                } else {
                    pending.extend(self.targets(path));
                }
            }
        }
        behind
    }

    /// Does the file that the build takes for the import give `name`, itself or from behind it?
    fn taken_gives(&self, case: &Case<'_>, name: &str) -> bool {
        let taken = case.taken.and_then(|at| self.by_index.get(&at).copied());
        taken.is_some_and(|at| self.behind(case, vec![at], name, false).other)
    }

    /// Does `reader` take the bare `name` from the import?
    fn takes_bare(&self, case: &Case<'_>, at: usize, name: &str) -> bool {
        let (own, reader) = (at == case.at, &self.list[at]);
        let import = case.import.join(".");
        let mut others = reader.given.imports.iter();
        let given = others.any(|one| !(own && one.path == import) && one.names.contains(name));
        if own {
            // Beside another import with the name, the file that the build takes is still read.
            return !given || self.taken_gives(case, name);
        }
        if given {
            return false;
        }
        let known = self.known.contains(name);
        if !known && case.both.iter().any(|both| *both == name) {
            return true;
        }
        let paths = reader.imports.iter();
        let start = paths.flat_map(|(path, _)| self.targets(path)).collect();
        self.behind(case, start, name, true).case
            && match case.taken {
                Some(_) => self.taken_gives(case, name),
                None => !known || !self.list[case.at].of_root,
            }
    }

    /// Does `reader` take `name`, which it writes behind `module`, from the import?
    fn takes_of(&self, case: &Case<'_>, at: usize, module: &str, name: &str) -> bool {
        let own = at == case.at;
        let imports = self.list[at].given.under(module);
        if imports.is_empty() {
            return own;
        }
        let whole = case.import.join(".");
        let mut found = Behind::default();
        for import in imports {
            if own && import.path == whole {
                found.case = true;
            } else if import.names.contains(name) {
                found.other = true;
            } else {
                let start = self.targets(&segments(&import.path));
                let behind = self.behind(case, start, name, false);
                found.case |= behind.case;
                found.other |= behind.other;
            }
        }
        found.case && (!found.other || self.taken_gives(case, name))
    }

    /// The name that `reader` takes from the import: it reads the name or calls it as a method.
    fn read_by(&self, case: &Case<'_>, at: usize) -> Option<Read> {
        let module = self.list[at].module.as_ref()?;
        let mut here = BTreeSet::new();
        declared(&module.items, &mut here);
        let mut reads = free_names(module);
        // The names that only the call of a method can mean, with the method.
        let mut called = BTreeMap::new();
        for item in &module.items {
            nerve_walk::walk(item, &mut |node| {
                if let Node::MethodCall { method, .. } = node {
                    // `p.rank()` calls the function `pair_rank`.
                    let end = format!("_{method}");
                    for name in case.both.iter().filter(|name| name.ends_with(&end)) {
                        if reads.insert((None, name.as_str())) {
                            called.insert(name.as_str(), method);
                        }
                    }
                }
            });
        }
        let taken = reads.into_iter().find(|&(module, name)| match module {
            Some(module) => case.names.contains(name) && self.takes_of(case, at, module, name),
            None => {
                case.bare.contains(name) && !here.contains(name) && self.takes_bare(case, at, name)
            }
        });
        taken.map(|(module, name)| Read {
            name: name.to_string(),
            method: called
                .get(name)
                .filter(|_| module.is_none())
                .cloned()
                .cloned(),
        })
    }

    /// The first name that a file takes from the import: a file of the root package, and any file
    /// when a dependency has the import. The file that has the import comes first.
    pub(super) fn read(&self, case: &Case<'_>) -> Option<Read> {
        let all = !self.list[case.at].of_root;
        let ours = |at: &usize| *at != case.at && (all || self.list[*at].of_root);
        let mut order = std::iter::once(case.at).chain((0..self.list.len()).filter(ours));
        order.find_map(|at| self.read_by(case, at))
    }
}

impl Reader {
    fn new<'p, 'f: 'p>(
        pool: &Pool<'_>,
        file: PathBuf,
        packages: impl Iterator<Item = &'p Package<'f>> + Clone,
        of_root: bool,
    ) -> Self {
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        let module = crate::parser::parse(&text).ok();
        let items = module.as_ref().map_or(&[][..], |module| &module.items);
        let global = |path: &[String]| pool.global(path);
        Self {
            given: Given::of(items, packages, pool.walked, &global),
            shown: names_given(&file),
            imports: imports_of(items),
            file,
            module,
            of_root,
        }
    }
}
