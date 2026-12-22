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
use std::path::Path;

use super::path_deps::{DepRoot, module_key};
use super::single_file_scope::link_import_map;
use super::source_snapshot::SourceSnapshot;
use crate::ast::{Module, Node};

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

/// The sources of the program without each file that no import reaches and that declares a name
/// of another file; `None` when there is no such file.
pub(super) fn leave_out(
    snapshot: &SourceSnapshot,
    entry: &Path,
    root: &Path,
    dep_roots: &[DepRoot],
) -> Option<SourceSnapshot> {
    if snapshot.iter().count() < 2 {
        return None;
    }
    let mut paths = Vec::new();
    let mut parsed = Vec::new();
    for (path, text) in snapshot.iter() {
        // A file that does not parse stays in: the build reports it.
        let module = crate::parser::parse(text).ok()?;
        paths.push(path.to_path_buf());
        parsed.push((module_key(path, root, dep_roots), module));
    }
    let at = paths.iter().position(|path| path == entry)?;
    let reached = reached(&parsed[at].0, &parsed);
    let declared: Vec<Declared> = parsed
        .iter()
        .map(|(_, module)| {
            let mut found = Declared::default();
            found.add(&module.items);
            found
        })
        .collect();
    let words: Vec<BTreeSet<&str>> = snapshot.iter().map(|(_, text)| words(text)).collect();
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
    // A name that no other file declares and that another file writes: that file uses this one.
    let used = |at: usize| {
        let own = |name: &&String| !others(at).any(|other| declared[other].all.contains(*name));
        let written = |name: &String| others(at).any(|other| words[other].contains(name.as_str()));
        declared[at].all.iter().filter(own).any(written)
    };
    let mut out = BTreeSet::new();
    for (at, (module, _)) in parsed.iter().enumerate() {
        if !reached.contains(module)
            && !used(at)
            && let Some(name) = shared(at)
        {
            eprintln!(
                "note: `{module}` is not imported and declares `{name}` of another module: it is \
                 not part of this build"
            );
            out.insert(paths[at].clone());
        }
    }
    (!out.is_empty()).then(|| snapshot.without(&out))
}
