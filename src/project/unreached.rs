// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A source file that the program does not import must not change the program.
//!
//! An executable build compiles every source file beside the entry into one symbol space. A
//! file that no import reaches could declare a name of an imported module: then `lib_a.v()` was
//! refused (`E2003`), a constant was unknown (`E2002`), or the link failed on two definitions.
//! Such a file is left out of the build. A file that shares no name stays in, and so does one
//! that another file uses without an import.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};

use super::path_deps::{DepRoot, module_key};
use super::single_file_scope::link_import_map;
use super::source_snapshot::SourceSnapshot;
use super::sources::free_names::free_names;
use crate::ast::{Module, Node};
use crate::type_checker::nerve_walk;

/// The names that a module declares.
#[derive(Default)]
struct Declared {
    /// Public functions and constants: two modules cannot both give one of these a value.
    shared: BTreeSet<String>,
    all: BTreeSet<String>,
}

impl Declared {
    fn add(&mut self, items: &[Node]) {
        for item in items {
            let (name, shared) = match item {
                Node::FnDef(fd, _) => (&fd.name, fd.is_pub),
                Node::Const { name, .. } => (name, true),
                Node::StructDef { name, .. }
                | Node::EnumDef { name, .. }
                | Node::TypeAlias { name, .. } => (name, false),
                // A sibling calls these without an import, as it calls a function.
                Node::ExternBlock { fns, .. } => {
                    self.all.extend(fns.iter().map(|f| f.name.clone()));
                    continue;
                }
                Node::Block { stmts, .. } => {
                    self.add(stmts);
                    continue;
                }
                _ => continue,
            };
            self.all.insert(name.clone());
            if shared {
                self.shared.insert(name.clone());
            }
        }
    }
}

/// Every word of `text`: a file may name a sibling's item without an import.
fn words(text: &str) -> BTreeSet<&str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .collect()
}

/// Does `text` write `name` with no owner? `helper.name` and an import that lists `name` say which
/// one they mean.
fn writes_alone(text: &str, name: &str) -> bool {
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut alone = false;
    for line in text.lines() {
        let at_import = line.trim_start().starts_with("import ");
        for (at, _) in line.match_indices(name) {
            let (before, after) = (&line[..at], &line[at + name.len()..]);
            if before.ends_with(is_word) || after.starts_with(is_word) {
                continue;
            }
            if at_import {
                return false;
            }
            alone |= !before.trim_end().ends_with('.');
        }
    }
    alone
}

/// The names that `module` binds as its own locals, never calls and reads nowhere else: where it
/// writes such a name, it means its local and not the item of a sibling.
fn own_locals(module: &Module) -> BTreeSet<&str> {
    let mut bound = BTreeSet::new();
    let mut called = BTreeSet::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| match node {
            Node::Let { name, .. } => {
                bound.insert(name.as_str());
            }
            Node::LetTuple { names, .. } => bound.extend(names.iter().map(String::as_str)),
            Node::For { var, .. } | Node::ForEach { var, .. } => {
                bound.insert(var.as_str());
            }
            Node::FnDef(fd, _) => bound.extend(fd.params.iter().map(|p| p.name.as_str())),
            Node::Call { callee, .. } => {
                called.insert(callee.as_str());
            }
            _ => {}
        });
    }
    let free = free_names(module);
    bound.retain(|name| !called.contains(name) && !free.iter().any(|(_, read)| read == name));
    bound
}

/// The modules that `entry` imports, directly or through another module.
fn reached(entry: &str, parsed: &[(String, Module)]) -> BTreeSet<String> {
    let mut targets: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for ((owner, _), target) in link_import_map(parsed) {
        targets.entry(owner).or_default().push(target);
    }
    let mut found = BTreeSet::from([entry.to_string()]);
    let mut pending = vec![entry.to_string()];
    while let Some(module) = pending.pop() {
        for target in targets.get(&module).into_iter().flatten() {
            if found.insert(target.clone()) {
                pending.push(target.clone());
            }
        }
    }
    found
}

/// One file that is not part of the program.
struct LeftOut {
    path: PathBuf,
    module: String,
    /// The name of it that another file declares too.
    shared: String,
    /// A name that another file of its package takes from it, and that only another package
    /// declares too: without the file, that name would mean the one of the other package.
    taken: Option<String>,
}

/// The sources of the program without each file that no import reaches and that declares a name
/// of another file; `None` when there is no such file. The C code of the build calls `c_calls`.
/// A file that its own package uses under a name of another package is an error.
pub(super) fn leave_out(
    snapshot: &SourceSnapshot,
    entry: &Path,
    root: &Path,
    dep_roots: &[DepRoot],
    c_calls: &BTreeSet<String>,
) -> Result<Option<SourceSnapshot>> {
    let files: Vec<(&Path, &str)> = snapshot.iter().collect();
    let Some(out) = left_out(&files, entry, root, dep_roots, c_calls) else {
        return Ok(None);
    };
    for LeftOut { module, taken, .. } in &out {
        if let Some(name) = taken {
            return Err(anyhow!(
                "`{module}` and a path dependency both declare `{name}`, another file of the package \
                 writes `{name}`, and nothing imports `{module}`: import the module that it means, or \
                 rename one of the two"
            ));
        }
    }
    say(&out, "it is not part of this build");
    let paths = out.into_iter().map(|file| file.path).collect();
    Ok(Some(snapshot.without(&paths)))
}

/// Name each file that is `out`, and what that means for the command.
fn say(out: &[LeftOut], so: &str) {
    for LeftOut { module, shared, .. } in out {
        eprintln!(
            "note: `{module}` is not imported and declares `{shared}` of another module: {so}"
        );
    }
}

/// The default source set without the files that the build leaves out, so that a
/// check with no path and the build read one set.
pub fn default_source_set(
    project_root: &Path,
    manifest: &super::ProjectManifest,
) -> Result<Option<Vec<PathBuf>>> {
    let Some(mut set) = super::sources::default_source_set(project_root, manifest)? else {
        return Ok(None);
    };
    let block = manifest.targets.get(manifest.build.target.as_str());
    if block.is_some_and(|target| target.sources.is_some()) {
        return Ok(Some(set)); // A declared list is the program.
    }
    let Ok(entry) = super::resolve_project_entry(project_root, &manifest.build.entry) else {
        return Ok(Some(set));
    };
    // A file that cannot be read stays: the check reports it.
    let texts: Vec<(PathBuf, String)> = set
        .iter()
        .filter_map(|path| Some((path.clone(), fs::read_to_string(path).ok()?)))
        .collect();
    let files: Vec<(&Path, &str)> = texts
        .iter()
        .map(|(path, text)| (path.as_path(), text.as_str()))
        .collect();
    let root = entry.parent().unwrap_or(project_root);
    let has_c = |target: &super::TargetConfig| target.native_sources.is_some();
    if manifest.targets.values().any(has_c) {
        return Ok(Some(set)); // The C code may call a function of any file.
    }
    if let Some(out) = left_out(&files, &entry, root, &[], &BTreeSet::new()) {
        say(&out, "a build leaves it out, and so does this check");
        set.retain(|path| !out.iter().any(|left| left.path == *path));
    }
    Ok(Some(set))
}

/// Each file that is not part of the program.
fn left_out(
    files: &[(&Path, &str)],
    entry: &Path,
    root: &Path,
    dep_roots: &[DepRoot],
    c_calls: &BTreeSet<String>,
) -> Option<Vec<LeftOut>> {
    if files.len() < 2 {
        return None;
    }
    let mut parsed = Vec::new();
    for (path, text) in files {
        // A file that does not parse stays in: the build reports it.
        let module = crate::parser::parse(text).ok()?;
        parsed.push((module_key(path, entry, root, dep_roots), module));
    }
    let at = files.iter().position(|(path, _)| *path == entry)?;
    let reached = reached(&parsed[at].0, &parsed);
    let declared: Vec<Declared> = parsed
        .iter()
        .map(|(_, module)| {
            let mut found = Declared::default();
            found.add(&module.items);
            found
        })
        .collect();
    let words: Vec<BTreeSet<&str>> = files.iter().map(|(_, text)| words(text)).collect();
    let locals: Vec<BTreeSet<&str>> = parsed.iter().map(|(_, m)| own_locals(m)).collect();
    let others = |at: usize| (0..declared.len()).filter(move |other| *other != at);
    let shared = |at: usize| {
        let mut found = others(at).filter_map(|other| {
            declared[other]
                .shared
                .intersection(&declared[at].shared)
                .next()
        });
        found.next()
    };
    let writes = |other: usize, name: &String| {
        words[other].contains(name.as_str()) && !locals[other].contains(name.as_str())
    };
    // The dependency of a file, `None` for a file of the root package.
    let package = |at: usize| {
        let of = |dep: &DepRoot| files[at].0.starts_with(&dep.root);
        dep_roots.iter().position(of)
    };
    let taken = |at: usize| {
        let here = || others(at).filter(|other| package(*other) == package(at));
        let one_here = |name: &&String| !here().any(|other| declared[other].all.contains(*name));
        let mut names = declared[at].all.iter().filter(one_here);
        names.find(|name| {
            here().any(|other| writes(other, name) && writes_alone(files[other].1, name))
        })
    };
    // A name that no other file declares and that another file writes: that file uses this one.
    let used = |at: usize| {
        let own = |name: &&String| !others(at).any(|other| declared[other].all.contains(*name));
        let written = |name: &String| others(at).any(|other| writes(other, name));
        let from_c = |name: &String| c_calls.contains(name);
        declared[at].all.iter().any(from_c) || declared[at].all.iter().filter(own).any(written)
    };
    let mut out = Vec::new();
    for (at, (module, _)) in parsed.iter().enumerate() {
        // A `std` module of the project is imported as `std.<m>`, which `reached` does not map.
        if !module.starts_with("crate.std.") && !reached.contains(module) && !used(at) {
            if let Some(name) = shared(at) {
                out.push(LeftOut {
                    path: files[at].0.to_path_buf(),
                    module: module.clone(),
                    shared: name.clone(),
                    taken: taken(at).cloned(),
                });
            }
        }
    }
    (!out.is_empty()).then_some(out)
}
