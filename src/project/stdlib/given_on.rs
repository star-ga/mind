// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The std modules that another std module gives on with `pub import`, joined by use.
//!
//! `std.fs` gives `std.fs_dir` on, so a program with `import std.fs;` calls `read_dir`, and the
//! module joins the compile of that program. The question is asked for each file: a name is its own
//! where the file defines it, or where an import of the file gives a function of the program. Then
//! nothing joins for it. A function without `pub` of another file hides none, and neither does one
//! that no import gives. A program that uses no such name compiles as if the line were not there, so
//! its names, its bytes and its messages stay, and nothing is parsed.
//!
//! A std module names the module of the code itself, with a plain `import`.
//
// Rust today; the MIND replacement is the module table of the self-hosted checker.

#[cfg(feature = "cross-module-imports")]
use std::cell::OnceCell;
use std::collections::BTreeSet;

use super::load::std_import_roots;
use crate::ast::{Literal, Module, Node};
#[cfg(feature = "cross-module-imports")]
use crate::project::module_table::{ModuleTable, build_module_table, members::imports_function};
use crate::project::sources::free_names::{FreeName, free_names};
use crate::type_checker::nerve_walk::walk;

/// One file of a program: its module path (empty where it stands alone) and its tree.
pub(crate) type File<'p> = (String, &'p Module);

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

/// The std modules whose functions the std modules `imports` give to a file: these, and those that
/// they give on.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn with_given(imports: impl IntoIterator<Item = String>) -> BTreeSet<String> {
    let mut open: Vec<String> = imports.into_iter().collect();
    open.retain(|path| path.starts_with("std."));
    let mut out = BTreeSet::new();
    while let Some(path) = open.pop() {
        if out.insert(path.clone()) {
            open.extend(
                super::declared_std_module(&path)
                    .map(passes)
                    .unwrap_or_default(),
            );
        }
    }
    out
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
    let mut items = module.items.iter();
    let known = |item| {
        matches!(
            item,
            &Node::FnDef(..) | &Node::ExternBlock { .. } | &Node::Import { .. }
        )
    };
    items.all(known).then(|| own(module))
}

/// The functions with `pub` and the C functions that `module` declares itself. A part that declares
/// one of them too does not give it: `close` of `import std.fs;` is the one of std.fs.
fn own(module: &Module) -> BTreeSet<&str> {
    let mut out = BTreeSet::new();
    for item in &module.items {
        match item {
            Node::FnDef(def, _) if def.is_pub => _ = out.insert(def.name.as_str()),
            Node::ExternBlock { fns, .. } => out.extend(fns.iter().map(|f| f.name.as_str())),
            _ => {}
        }
    }
    out
}

/// The words of one file: the names that it reads and does not bind, and those that it defines.
struct Words<'p> {
    read: BTreeSet<FreeName<'p>>,
    /// The names of `read` that stand in a call.
    called: BTreeSet<&'p str>,
    functions: BTreeSet<String>,
    /// Its constants: a call never means one.
    values: BTreeSet<&'p str>,
}

impl<'p> Words<'p> {
    fn of(file: &'p Module) -> Self {
        let mut read = free_names(file);
        let mut called = BTreeSet::new();
        for item in &file.items {
            walk(item, &mut |node| match node {
                Node::Call { callee, .. } => _ = called.insert(callee.as_str()),
                // `fs.f()` can stand as a method of `fs`; the method of a value is none of std.
                Node::MethodCall {
                    receiver, method, ..
                } => match &**receiver {
                    Node::Lit(Literal::Ident(word), _) if read.contains(&(None, word)) => {
                        read.insert((Some(word), method));
                    }
                    _ => {}
                },
                _ => {}
            });
        }
        let mut functions = BTreeSet::new();
        crate::number_fns::declared(&file.items, &mut functions);
        let mut values = BTreeSet::new();
        constants(&file.items, &mut values);
        functions.retain(|name| !values.contains(name.as_str()));
        Self {
            read,
            called,
            functions,
            values,
        }
    }

    /// Does the file itself answer the bare `name`?
    fn owns(&self, name: &str) -> bool {
        self.functions.contains(name) || self.values.contains(name) && !self.called.contains(name)
    }
}

/// The constants of `items`.
fn constants<'p>(items: &'p [Node], out: &mut BTreeSet<&'p str>) {
    for item in items {
        match item {
            Node::Const { name, .. } | Node::Let { name, .. } => _ = out.insert(name),
            Node::Block { stmts, .. } => constants(stmts, out),
            _ => {}
        }
    }
}

/// The files of one program, with the words of each.
struct Program<'p> {
    #[cfg(feature = "cross-module-imports")]
    files: &'p [File<'p>],
    words: Vec<Words<'p>>,
    #[cfg(feature = "cross-module-imports")]
    table: OnceCell<ModuleTable>,
}

impl<'p> Program<'p> {
    fn of(files: &'p [File<'p>]) -> Self {
        Self {
            #[cfg(feature = "cross-module-imports")]
            files,
            words: files.iter().map(|(_, file)| Words::of(file)).collect(),
            #[cfg(feature = "cross-module-imports")]
            table: OnceCell::new(),
        }
    }

    /// Does a file read `name` where neither it nor an import of it has a function of the program?
    fn wants(&self, name: &str) -> bool {
        (0..self.words.len()).any(|at| {
            let of_name = self.words[at].read.iter().filter(|(_, read)| *read == name);
            let mut open = of_name.filter(|(word, _)| {
                (word.is_some() || !self.words[at].owns(name)) && !self.gives(at, *word, name)
            });
            open.next().is_some()
        })
    }

    /// Does an import give the file `at` a function `name` of another file, behind `word` where one
    /// stands before the name?
    #[cfg(feature = "cross-module-imports")]
    fn gives(&self, at: usize, word: Option<&str>, name: &str) -> bool {
        if !self.words.iter().any(|file| file.functions.contains(name)) {
            return false;
        }
        let table = self.table.get_or_init(|| build_module_table(self.files));
        imports_function(table, &self.files[at].0, word, name)
    }

    /// Without the project loader a program is one file.
    #[cfg(not(feature = "cross-module-imports"))]
    fn gives(&self, _at: usize, _word: Option<&str>, _name: &str) -> bool {
        false
    }
}

/// The modules that join the compile of `files`, the files of one program. `read` gives the
/// declarations of a std module.
pub(crate) fn joined<'s>(
    files: &[File],
    read: impl Fn(&str) -> Option<&'s Module>,
) -> BTreeSet<String> {
    let roots = files.iter().flat_map(|(_, file)| std_import_roots(file));
    let roots: BTreeSet<String> = roots.collect();
    let mut open: Vec<_> = roots.into_iter().map(|r| (r, BTreeSet::new())).collect();
    // Each part, with the names of the modules on the way to it.
    let mut given = Vec::new();
    while let Some((path, hidden)) = open.pop() {
        let Some(module) = read(&path) else { continue };
        for part in passes(module) {
            let part = (part, &hidden | &own(module));
            if !given.contains(&part) {
                given.push(part.clone());
                open.push(part);
            }
        }
    }
    if given.is_empty() {
        return BTreeSet::new();
    }
    let program = Program::of(files);
    given.retain(|(path, hidden)| wanted(path, hidden, &program, &read, &mut BTreeSet::new()));
    given.into_iter().map(|(path, _)| path).collect()
}

/// Does the program use a name of the module `path`, or of one that this module gives on? A name of
/// `hidden` is one of a module that gives this one on.
fn wanted<'s>(
    path: &str,
    hidden: &BTreeSet<&'s str>,
    program: &Program,
    read: &impl Fn(&str) -> Option<&'s Module>,
    seen: &mut BTreeSet<String>,
) -> bool {
    let Some(module) = read(path).filter(|_| seen.insert(path.to_string())) else {
        return false;
    };
    let names = functions(module);
    let used = names.is_none_or(|names| names.difference(hidden).any(|name| program.wants(name)));
    let hidden = hidden | &own(module);
    let mut behind = passes(module).into_iter();
    used || behind.any(|path| wanted(&path, &hidden, program, read, seen))
}

#[cfg(all(test, feature = "cross-module-imports"))]
#[path = "given_on_tests.rs"]
mod tests;
