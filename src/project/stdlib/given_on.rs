// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The std modules that another std module gives on with `pub import`, joined by use.
//!
//! `std.fs` gives `std.fs_text` on, so a program with `import std.fs;` calls `write_text`, and the
//! module joins the compile of that program. A name that the program defines itself, in any of its
//! files, is its own: then nothing joins for it. A program that uses no such name compiles as if
//! the line were not there, so its names, its bytes and its messages stay, and nothing is parsed.
//!
//! A std module names the module of the code itself, with a plain `import`.
//
// Rust today; the MIND replacement is the module table of the self-hosted checker.

use std::collections::BTreeSet;

use super::load::std_import_roots;
use crate::ast::{Literal, Module, Node};
use crate::type_checker::nerve_walk::walk;

/// The `pub import` paths of `module`, dotted, that name a std module.
pub(crate) fn passes(module: &Module) -> Vec<String> {
    let paths = module.items.iter().filter_map(|item| match item {
        Node::Import {
            path, public: true, ..
        } => Some(path),
        _ => None,
    });
    let std = paths.filter(|path| path.first().is_some_and(|first| first == "std"));
    std.map(|path| path.join(".")).collect()
}

/// The std imports of the std module `module` without the ones that it gives on.
pub(crate) fn plain(module: &Module) -> Vec<String> {
    let given = passes(module);
    let mut paths = std_import_roots(module);
    paths.retain(|path| !given.contains(path));
    paths
}

/// The functions that `module` gives, or `None` when it gives something else too: the use of a
/// constant or of a type is not looked for, so such a module always joins.
pub(crate) fn functions(module: &Module) -> Option<BTreeSet<&str>> {
    let mut out = BTreeSet::new();
    for item in &module.items {
        match item {
            Node::FnDef(def, _) if def.is_pub => _ = out.insert(def.name.as_str()),
            Node::ExternBlock { fns, .. } => out.extend(fns.iter().map(|f| f.name.as_str())),
            Node::FnDef(..) | Node::Import { .. } => {}
            _ => return None,
        }
    }
    Some(out)
}

/// The words of a program: the names that it calls or reads, and those that it defines.
#[derive(Default)]
pub(crate) struct Words<'p> {
    pub(crate) used: BTreeSet<&'p str>,
    pub(crate) defined: BTreeSet<String>,
}

impl<'p> Words<'p> {
    pub(crate) fn add(&mut self, program: &'p Module) {
        crate::number_fns::declared(&program.items, &mut self.defined);
        for item in &program.items {
            // A parameter or a `let` of a function hides a name in it.
            let mut local = BTreeSet::new();
            walk(item, &mut |node| match node {
                Node::FnDef(def, _) => local.extend(def.params.iter().map(|p| p.name.as_str())),
                Node::Let { name, .. } => _ = local.insert(name),
                _ => {}
            });
            let mut used = |name: &'p str| _ = !local.contains(name) && self.used.insert(name);
            walk(item, &mut |node| match node {
                Node::Call { callee, .. } => {
                    callee
                        .rsplit(['.', ':'])
                        .next()
                        .into_iter()
                        .for_each(&mut used);
                }
                Node::Lit(Literal::Ident(name), _) => used(name),
                // `fs.f()` can stand as a method of `fs`; the method of a value is none of std.
                Node::MethodCall {
                    receiver, method, ..
                } => match &**receiver {
                    Node::Lit(Literal::Ident(word), _) if !local.contains(word.as_str()) => {
                        used(method);
                    }
                    _ => {}
                },
                _ => {}
            });
        }
    }

    fn wants(&self, name: &str) -> bool {
        self.used.contains(name) && !self.defined.contains(name)
    }
}

/// The modules that join the compile of `programs`, the files of one program. `read` gives the
/// declarations of a std module.
pub(crate) fn joined<'s>(
    programs: &[&Module],
    read: impl Fn(&str) -> Option<&'s Module>,
) -> BTreeSet<String> {
    let mut open: Vec<String> = programs.iter().flat_map(|p| std_import_roots(p)).collect();
    let mut seen = BTreeSet::new();
    let mut given = Vec::new();
    while let Some(path) = open.pop() {
        if seen.insert(path.clone()) {
            let found = read(&path).map(passes).unwrap_or_default();
            open.extend(found.iter().cloned());
            given.extend(found);
        }
    }
    if given.is_empty() {
        return BTreeSet::new();
    }
    let mut words = Words::default();
    programs.iter().for_each(|program| words.add(program));
    given.retain(|path| wanted(path, &words, &read, &mut BTreeSet::new()));
    given.into_iter().collect()
}

/// Does the program use a name of the module `path`, or of one that this module gives on?
fn wanted<'s>(
    path: &str,
    words: &Words,
    read: &impl Fn(&str) -> Option<&'s Module>,
    seen: &mut BTreeSet<String>,
) -> bool {
    let Some(module) = read(path).filter(|_| seen.insert(path.to_string())) else {
        return false;
    };
    let own = functions(module).is_none_or(|names| names.iter().any(|name| words.wants(name)));
    let mut behind = passes(module).into_iter();
    own || behind.any(|path| wanted(&path, words, read, seen))
}

#[cfg(all(test, feature = "cross-module-imports"))]
#[path = "given_on_tests.rs"]
mod tests;
