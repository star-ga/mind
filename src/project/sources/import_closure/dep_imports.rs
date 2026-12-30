// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! What an import of a path dependency may bind. A build has one name space, so an import that
//! a dependency means for its own package, or for a package that only it declares, could bind a
//! module of another package and give another value. Such a program is refused by name.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};

use super::dep_copy::same_module;
use super::dep_given::Given;
use super::{declared_imports, module_path_of};
use crate::ast::Node;
use crate::project::DependencySpec;
use crate::project::artifact::{bare_name, below_target, resolve_import_module};
use crate::project::one_read;
use crate::project::path_deps::{DepRoot, resolve_dep};
use crate::project::sources::canonical_project_root;
use crate::project::sources::free_names::free_names;
use crate::project::sources::module_names::TwoFiles;
use crate::type_checker::nerve_walk;

/// The modules of one package, and the resolution of an import inside it.
pub(super) struct Package<'a> {
    pub(super) keys: BTreeMap<String, &'a PathBuf>,
    stems: BTreeMap<String, Vec<String>>,
}

impl<'a> Package<'a> {
    pub(super) fn new(dep: &'a DepRoot) -> Self {
        Self::of(&dep.root, &dep.files)
    }

    /// The package with the source root `root` and these `files`.
    pub(super) fn of(root: &Path, files: &'a [PathBuf]) -> Self {
        let mut keys = BTreeMap::new();
        let mut stems = BTreeMap::<String, Vec<String>>::new();
        for file in files {
            let key = module_path_of(file, root);
            if key == "crate" {
                continue;
            }
            let stem = file.file_stem().and_then(|stem| stem.to_str());
            if let Some(stem) = stem.filter(|_| !below_target(file, root)) {
                stems.entry(stem.to_string()).or_default().push(key.clone());
            }
            keys.insert(key, file);
        }
        Self { keys, stems }
    }

    /// The module path that `path` names.
    pub(super) fn key_of(&self, path: &[String]) -> Option<String> {
        resolve_import_module(
            path,
            |key| self.keys.contains_key(key),
            |stem| {
                let found = self.stems.get(stem);
                found.and_then(|keys| (keys.len() == 1).then(|| keys[0].clone()))
            },
        )
    }

    pub(super) fn resolve(&self, path: &[String]) -> Option<&'a PathBuf> {
        self.keys.get(&self.key_of(path)?).copied()
    }

    /// The files that `path` names: the one of [`Self::resolve`], or each module whose path ends
    /// with its one word.
    pub(super) fn named(&self, path: &[String]) -> Vec<&'a PathBuf> {
        if let Some(file) = self.resolve(path) {
            return vec![file];
        }
        let [name] = path else {
            return Vec::new();
        };
        let ends = |key: &str| bare_name(key) == Some(name.as_str());
        let named = self.keys.iter().filter(|(key, _)| ends(key));
        named.map(|(_, file)| *file).collect()
    }
}

/// The package `dep`, then each one that it and the root package both declare.
pub(super) fn packages_of<'a>(
    root: &Path,
    dep: &'a DepRoot,
    deps: &'a [DepRoot],
) -> Vec<Package<'a>> {
    let by_path = declared_by_path(root, dep);
    let both = |next: &&DepRoot| by_path.iter().any(|one| one.dir == next.dir);
    let seen = std::iter::once(dep).chain(deps.iter().filter(both));
    seen.map(Package::new).collect()
}

/// The packages that `dep` declares by path, without the root package, by name.
fn declared_by_path(root: &Path, dep: &DepRoot) -> Vec<DepRoot> {
    let mut found: Vec<DepRoot> = dep
        .declares
        .dependencies
        .iter()
        .filter_map(|(name, spec)| match spec {
            // One that does not resolve gives the build no module to compare.
            DependencySpec::Path { path, .. } => resolve_dep(&dep.dir, name, path).ok(),
            _ => None,
        })
        .filter(|next| next.dir != root)
        .collect();
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

/// The packages that `dep` declares by path and the root package does not.
fn undeclared(root: &Path, dep: &DepRoot, deps: &[DepRoot]) -> Vec<DepRoot> {
    let mut found = declared_by_path(root, dep);
    found.retain(|next| deps.iter().all(|known| known.dir != next.dir));
    found
}

/// The names that the items of a module declare.
pub(super) fn declared(items: &[Node], out: &mut BTreeSet<String>) {
    for item in items {
        match item {
            Node::FnDef(fd, _) => {
                out.insert(fd.name.clone());
            }
            Node::Const { name, .. }
            | Node::StructDef { name, .. }
            | Node::EnumDef { name, .. }
            | Node::TypeAlias { name, .. } => {
                out.insert(name.clone());
            }
            Node::Block { stmts, .. } => declared(stmts, out),
            _ => {}
        }
    }
}

fn names_of(text: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    if let Ok(module) = crate::parser::parse(text) {
        declared(&module.items, &mut names);
    }
    names
}

/// The words that `items` write before a name of their own crate root. An import of a module of
/// the package `own` gives none.
fn root_words<'m>(items: &'m [Node], own: &Package<'_>) -> BTreeSet<&'m str> {
    let mut words = BTreeSet::from(["crate"]);
    for item in items {
        nerve_walk::walk(item, &mut |node| {
            if let Node::Import { path, alias, .. } = node {
                let of_root = path.first().is_some_and(|first| first == "crate");
                if of_root && own.resolve(path).is_none() {
                    words.extend(path.last().map(String::as_str));
                    words.extend(alias.as_deref());
                }
            }
        });
    }
    words
}

/// The words that `items` write for their own root file after `import main;`.
fn main_words(items: &[Node]) -> BTreeSet<&str> {
    let mut words = BTreeSet::new();
    for item in items {
        nerve_walk::walk(item, &mut |node| {
            if let Node::Import { path, alias, .. } = node {
                if *path == ["main"] {
                    words.insert("main");
                    words.extend(alias.as_deref());
                }
            }
        });
    }
    words
}

pub(super) fn names_in<'f>(files: impl Iterator<Item = &'f PathBuf>) -> BTreeSet<String> {
    files
        .filter_map(|file| fs::read_to_string(file).ok())
        .flat_map(|text| names_of(&text))
        .collect()
}

/// The names that `file` can give an import: what it declares and its external names; and whether
/// it passes names of other modules on.
pub(super) fn given_by(file: &Path) -> (BTreeSet<String>, bool) {
    let text = fs::read_to_string(file).unwrap_or_default();
    let mut names = names_of(&text);
    let mut passes_on = false;
    let Ok(module) = crate::parser::parse(&text) else {
        return (names, passes_on);
    };
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| match node {
            Node::ExternBlock { fns, .. } => names.extend(fns.iter().map(|f| f.name.clone())),
            Node::ExternConst { name, .. } => {
                names.insert(name.clone());
            }
            Node::Import { public: true, .. } => passes_on = true,
            _ => {}
        });
    }
    (names, passes_on)
}

/// The names that only files of `own` declare which are no part of this build, whose files are
/// `members`, and that a file of another package gives here.
fn absent_names(own: &Package<'_>, members: &BTreeSet<&PathBuf>) -> BTreeSet<String> {
    let files = own.keys.values().copied();
    let (present, absent): (Vec<_>, Vec<_>) = files.partition(|file| members.contains(file));
    let others = members.iter().filter(|file| !present.contains(file));
    let others: BTreeSet<String> = others.flat_map(|file| given_by(file).0).collect();
    let present = names_in(present.into_iter());
    let mut names = names_in(absent.into_iter());
    names.retain(|name| others.contains(name) && !present.contains(name));
    names
}

/// Every name that `next` can give an import: what its files declare, its external names, and,
/// when it passes names on, what the packages that it declares can give.
fn given(
    root: &Path,
    next: &DepRoot,
    deps: &[DepRoot],
    seen: &mut BTreeSet<PathBuf>,
) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let mut passes_on = false;
    for file in &next.files {
        let (own, on) = given_by(file);
        names.extend(own);
        passes_on |= on;
    }
    if seen.insert(next.dir.clone()) && passes_on {
        for deeper in undeclared(root, next, deps) {
            names.extend(given(root, &deeper, deps, seen));
        }
    }
    names
}

/// The names of the crate-root files of `dep`: they are not modules of the build.
fn crate_root_names(dep: &DepRoot) -> BTreeSet<String> {
    let roots = dep.files.iter();
    let mut names = names_in(roots.filter(|file| module_path_of(file, &dep.root) == "crate"));
    names.remove("main");
    names
}

/// Check each import of each dependency member of the closure. `global` is the file that the
/// build as a whole takes for an import.
pub(super) fn check<'w>(
    project_root: &Path,
    deps: &[DepRoot],
    walked: &[PathBuf],
    included: &BTreeSet<usize>,
    primary_len: usize,
    global: impl Fn(&[String]) -> &'w [usize],
) -> Result<()> {
    if deps.is_empty() {
        return Ok(());
    }
    let root = canonical_project_root(project_root)?;
    let members: BTreeSet<&PathBuf> = included.iter().map(|&at| &walked[at]).collect();
    for dep in deps {
        let packages = packages_of(&root, dep, deps);
        let own = &packages[0];
        let nested = undeclared(&root, dep, deps);
        let of_root = crate_root_names(dep);
        for &index in included.range(primary_len..) {
            let file = &walked[index];
            if !file.starts_with(&dep.root) {
                continue;
            }
            let text = fs::read_to_string(file)
                .map_err(|e| anyhow!("cannot read project source {}: {e}", file.display()))?;
            let at = || format!("{} of path dependency `{}`", file.display(), dep.name);
            // A file that does not parse has no import here: the build reports it.
            let source = one_read::source(file, &text);
            let Some(module) = &source.parsed.module else {
                continue;
            };
            let mut here = BTreeSet::new();
            declared(&module.items, &mut here);
            let reads = free_names(module);
            let words = root_words(&module.items, own);
            let imports = declared_imports(&source);
            let imported = Given::of(&module.items, packages.iter(), walked, &global);
            for path in &imports {
                let import = path.join(".");
                if let Some(mine) = own.resolve(path) {
                    let Some(&other) = global(path).iter().find(|&&i| walked[i] != *mine) else {
                        continue;
                    };
                    let (mut theirs, passes_on) = given_by(mine);
                    // What the own module reads is no part of this build either.
                    theirs.extend(absent_names(own, &members));
                    let read = |&(module, name): &(Option<&str>, &str)| {
                        theirs.contains(name) && (module.is_some() || !here.contains(name))
                    };
                    // With one code, or with no name read, no value can be another one.
                    let reads_it = passes_on || reads.iter().any(read);
                    if reads_it && !same_module(&walked[other], mine, own) {
                        return Err(TwoFiles::error(format!(
                            "{} imports `{import}`: in its own package that is {}, but this \
                             build would take {}: rename one of the two modules",
                            at(),
                            mine.display(),
                            walked[other].display()
                        )));
                    }
                    continue;
                }
                let holds = |next: &&DepRoot| Package::new(next).resolve(path).is_some();
                if let Some(next) = nested.iter().find(holds) {
                    // Only a name that the file takes from it can give another value or fail
                    // later: an import that takes none is left as it is.
                    let theirs = given(&root, next, deps, &mut BTreeSet::new());
                    // With no module of this build behind the import, a name that another
                    // import of the file gives is the one of that import.
                    let absent = global(path).is_empty();
                    let read = reads.iter().find(|(module, name)| {
                        theirs.contains(*name)
                            && (module.is_some() || !here.contains(*name))
                            && !(absent && imported.gives(*module, name))
                    });
                    let nested = Package::new(next);
                    let one_code = |file: &PathBuf| {
                        let taken = global(path).first().map(|&at| &walked[at]);
                        taken.is_some_and(|taken| same_module(taken, file, &nested))
                    };
                    let one_value = nested.resolve(path).is_some_and(one_code);
                    if let Some((_, name)) = read.filter(|_| !one_value) {
                        let why = match global(path).first() {
                            Some(&other) => {
                                format!("this build would take {}", walked[other].display())
                            }
                            None => format!("`{name}` would not be taken from it"),
                        };
                        return Err(anyhow!(
                            "{} imports `{import}`, a module of `{}`, which only the Mind.toml \
                             of `{}` declares ({why}): declare `{}` in the [dependencies] of \
                             this project",
                            at(),
                            next.name,
                            dep.name,
                            next.name
                        ));
                    }
                }
                if *path == ["main"] {
                    let words = main_words(&module.items);
                    let behind = |module: &Option<&str>| module.is_some_and(|m| words.contains(m));
                    if let Some((_, name)) = reads.iter().find(|(module, _)| behind(module)) {
                        return Err(anyhow!(
                            "{} imports `main` and writes `{name}` of it, the crate root of `{}`. \
                             That file is not a module of this build: move `{name}` into a named \
                             module",
                            at(),
                            dep.name
                        ));
                    }
                }
                if path.first().is_some_and(|first| first == "crate") {
                    let used = |name: &&String| {
                        reads.iter().any(|(module, read)| match module {
                            Some(module) => words.contains(module) && read == name,
                            None => {
                                read == name && !here.contains(*name) && !imported.gives(None, name)
                            }
                        })
                    };
                    if let Some(name) = of_root.iter().find(used) {
                        return Err(anyhow!(
                            "{} imports `{import}` and writes `{name}`, which the crate root of \
                             `{}` declares. That file is not a module of this build, so the name \
                             would not be the one of `{}`: move `{name}` into a named module",
                            at(),
                            dep.name,
                            dep.name
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}
