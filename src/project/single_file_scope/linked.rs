// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The code that a build links beside the bodies that the calls of the entry name: every
//! source of the project, imported or not, its C files and its libraries. A function there
//! that has the name of a runtime or std function takes its place. These lines go when the
//! module system written in MIND gives the source set.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::ast::{ExternBinding, Node};
use crate::project::build_lock::governing_root;
use crate::project::build_refusals::reject_second_program_entry;
use crate::project::sources::{canonical_project_root, module_path_of, resolve_build_sources};
use crate::project::stdlib::STDLIB_MIND_SOURCES;
use crate::project::{DEFAULT_TARGET_BLOCK, find_project_root_for_file_checked, load_manifest};

/// What a build of one file links.
#[derive(Default)]
pub struct Linked {
    /// Each function that a source defines or declares `extern`, with its module.
    pub functions: BTreeMap<String, String>,
    /// How many C files `native_sources` names, and libraries `bind` names.
    pub native: usize,
}

/// The set that `mindc build <entry>` links: the same selector, with `entry` as the entry.
pub fn linked(entry: &Path, target_block: &str) -> Result<Linked> {
    let entry = entry.canonicalize().context("cannot resolve the entry")?;
    let dir = entry.parent().unwrap_or(&entry);
    let (mut set, mut native) = (None, 0);
    if let Some(root) = governing_root(|| find_project_root_for_file_checked(dir))? {
        let root = canonical_project_root(&root)?;
        let targets = load_manifest(&root)?.targets;
        let target = targets.get(target_block);
        let target = target.or_else(|| targets.get(DEFAULT_TARGET_BLOCK));
        let path = entry.strip_prefix(&root)?.to_string_lossy();
        let declared = target.and_then(|t| t.sources.as_deref());
        native = target.map_or(0, |t| t.native_sources.iter().flatten().count());
        let files = resolve_build_sources(&root, &path, declared, false).ok();
        set = files.and_then(|(files, all)| functions(&files, if all { &root } else { dir }));
    }
    // A set that stops the build links nothing to the entry.
    let alone = || functions(std::slice::from_ref(&entry), dir);
    let mut out = set.or_else(alone).unwrap_or_default();
    out.native += native;
    Ok(out)
}

/// The functions and the libraries of `files`; `None` for a set that stops each build: a
/// source is no text, or two of them define `main`.
fn functions(files: &[PathBuf], base: &Path) -> Option<Linked> {
    let read = |file: &PathBuf| Some((file.clone(), std::fs::read_to_string(file).ok()?));
    let texts = files.iter().map(read).collect::<Option<Vec<_>>>()?;
    let pairs = texts
        .iter()
        .map(|(file, text)| (file.as_path(), text.as_str()));
    reject_second_program_entry(pairs.clone(), base).ok()?;
    let (mut out, mut libraries) = (Linked::default(), BTreeSet::new());
    for (file, text) in pairs {
        let bundled = STDLIB_MIND_SOURCES.iter().any(|(_, std)| *std == text);
        let Some(module) = crate::parser::parse(text).ok().filter(|_| !bundled) else {
            continue;
        };
        let mut names: Vec<String> = super::world_reach::lowered_methods(&module).collect();
        for item in &module.items {
            crate::type_checker::nerve_walk::walk(item, &mut |node| match node {
                Node::FnDef(fd, _) => names.push(fd.name.clone()),
                Node::ExternBlock { fns, binding, .. } => {
                    names.extend(fns.iter().map(|f| f.name.clone()));
                    if let ExternBinding::Library(name) = binding {
                        libraries.insert(name.clone());
                    }
                }
                _ => {}
            });
        }
        // No program defines a `__mind_` name; a declaration of one names the runtime.
        let names = names
            .into_iter()
            .filter(|n| !crate::number_fns::reserved(n));
        let owner = module_path_of(file, base);
        out.functions
            .extend(names.map(|name| (name, owner.clone())));
    }
    out.native = libraries.len();
    Some(out)
}
