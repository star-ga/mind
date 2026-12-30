// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the imports of a module give it by a bare name.

use std::cell::{OnceCell, RefCell};
use std::collections::BTreeSet;

use crate::ast::{Module, Node, TypeAnn};
use crate::parser::import_words::{Meant, Words};
use crate::project::active_module_table::ResolvedImportMap;
use crate::project::module_table::collect_module_exports;
use crate::project::one_read::Tree;
use crate::project::single_file_scope::link_import_map;
use crate::project::stdlib::bundled_module_ast;

/// A module by its path.
pub(crate) type Found<'a> = (&'a str, &'a Module);

/// The modules of a project, asked for what the imports of one of them give.
pub(crate) struct Imports<'a, M> {
    parsed: &'a [(String, M)],
    targets: OnceCell<ResolvedImportMap>,
}

/// The path and `pub` of each import of `items`.
fn imports<'a>(items: &'a [Node], out: &mut Vec<(&'a [String], bool)>) {
    for item in items {
        match item {
            Node::Import { path, public, .. } => out.push((path, *public)),
            Node::Block { stmts, .. } => imports(stmts, out),
            _ => {}
        }
    }
}

/// Do `items` show a function `wanted` to the other modules, by `pub` or in an `export` list?
pub(super) fn shows_function(items: &[Node], wanted: &str) -> bool {
    items.iter().any(|item| match item {
        Node::FnDef(fd, _) => fd.is_pub && fd.name == wanted,
        Node::Export { names, .. } => names.iter().any(|name| name == wanted),
        Node::Block { stmts, .. } => shows_function(stmts, wanted),
        _ => false,
    })
}

fn declares_function(items: &[Node], wanted: &str) -> bool {
    items.iter().any(|item| match item {
        Node::FnDef(fd, _) => fd.name == wanted,
        Node::ExternBlock { fns, .. } => fns.iter().any(|function| function.name == wanted),
        Node::Block { stmts, .. } => declares_function(stmts, wanted),
        _ => false,
    })
}

/// The written type and the value of the constant `wanted` of `items`.
pub(crate) fn declaration<'a>(
    items: &'a [Node],
    wanted: &str,
) -> Option<(Option<&'a TypeAnn>, &'a Node)> {
    items.iter().find_map(|item| match item {
        Node::Const {
            name, ty, value, ..
        } if name == wanted => Some((ty.as_ref(), &**value)),
        Node::Block { stmts, .. } => declaration(stmts, wanted),
        _ => None,
    })
}

fn declares_const(items: &[Node], wanted: &str) -> bool {
    declaration(items, wanted).is_some()
}

/// Has an import of the module the constant `name`, and does the module give it out? One without
/// `pub` is had and not given out; one that an `export` list leaves out is neither.
fn had(owner: &str, module: &Module, name: &str) -> (bool, bool) {
    let exports = collect_module_exports(owner, module);
    let has = |names: &[String]| names.iter().any(|known| known == name);
    (has(&exports.exported), !has(&exports.unshown))
}

/// Does the module give the constant `name` out? A private one hides none of another module.
pub(crate) fn gives_out(owner: &str, module: &Module, name: &str) -> bool {
    had(owner, module, name) == (true, true)
}

fn declares_struct(items: &[Node], wanted: &str) -> bool {
    items.iter().any(|item| match item {
        Node::StructDef { name, .. } => name == wanted,
        Node::Block { stmts, .. } => declares_struct(stmts, wanted),
        _ => false,
    })
}

impl<'a, M: Tree> Imports<'a, M> {
    pub(crate) fn new(parsed: &'a [(String, M)]) -> Self {
        Self {
            parsed,
            targets: OnceCell::new(),
        }
    }

    /// The module that the path `path`, written in `from`, names.
    fn target(&self, from: &str, path: &[String]) -> Option<Found<'a>> {
        let targets = self.targets.get_or_init(|| link_import_map(self.parsed));
        let joined = path.join(".");
        let named = |wanted: &str| {
            let mut all = self.parsed.iter();
            all.find(|(owner, _)| owner == wanted)
                .map(|(owner, module)| (owner.as_str(), module.borrow()))
        };
        let linked = targets.get(&(from.to_string(), path.to_vec()));
        if let Some(found) = linked.and_then(|linked| named(linked)) {
            return Some(found);
        }
        if let Some(found) = named(&joined).or_else(|| named(&format!("crate.{joined}"))) {
            return Some(found);
        }
        if path.first().is_some_and(|root| root == "std") {
            let module = bundled_module_ast(&joined)?;
            // A bundled module is no module of the program: it stands as `std`.
            return Some(("std", module));
        }
        let end = format!(".{joined}");
        let mut same = self
            .parsed
            .iter()
            .filter(|(owner, _)| owner.ends_with(&end));
        let (owner, module) = same.next()?;
        let alone = same.next().is_none();
        alone.then_some((owner.as_str(), module.borrow()))
    }

    /// The modules that give `from`, whose items are `items`, what `declares` finds under
    /// `name`: those of the imports that name it (`use m.name`), else of each import, followed
    /// through `pub import`. `None` when an import names no known module.
    fn givers(
        &self,
        from: &str,
        items: &[Node],
        name: &str,
        declares: fn(&[Node], &str) -> bool,
    ) -> Option<Vec<Found<'a>>> {
        let mut written = Vec::new();
        imports(items, &mut written);
        let (mut named, mut whole) = (Vec::new(), Vec::new());
        let mut known = true;
        for (path, _) in written {
            if let Some(target) = self.target(from, path) {
                whole.push(target);
                continue;
            }
            let item = path.split_last().filter(|(last, _)| *last == name);
            match item.and_then(|(_, module)| self.target(from, module)) {
                Some(target) => named.push(target),
                // `use m.other` is an item of a known module and gives no `name`.
                None => {
                    let parent = path.split_last().map(|(_, module)| module);
                    known &= parent.is_some_and(|module| self.target(from, module).is_some());
                }
            }
        }
        let pending = if named.is_empty() { whole } else { named };
        let found = self.follow(pending, name, declares);
        (known || !found.is_empty()).then_some(found)
    }

    /// The modules of `pending` that `declares` finds under `name`, else those that they pass it
    /// on from by `pub import`; in the order of their paths.
    fn follow(
        &self,
        mut pending: Vec<Found<'a>>,
        name: &str,
        declares: fn(&[Node], &str) -> bool,
    ) -> Vec<Found<'a>> {
        let mut seen = BTreeSet::new();
        let mut found: Vec<Found<'a>> = Vec::new();
        while let Some((path, module)) = pending.pop() {
            if !seen.insert((path, module as *const Module as usize)) {
                continue;
            }
            if declares(&module.items, name) {
                found.push((path, module));
                continue;
            }
            pending.extend(self.passed_on(path, module));
        }
        // A declaration of the project stands before one of std.
        let is_std = |path: &str| path == "std" || path.starts_with("std.");
        if found.iter().any(|(path, _)| !is_std(path)) {
            found.retain(|(path, _)| !is_std(path));
        }
        found.sort_by_key(|(path, _)| *path);
        found
    }

    /// The modules that the `pub import` lines of the module `from` name.
    fn passed_on(&self, from: &str, module: &'a Module) -> Vec<Found<'a>> {
        let mut written = Vec::new();
        imports(&module.items, &mut written);
        let public = written.into_iter().filter(|(_, public)| *public);
        public
            .filter_map(|(next, _)| self.target(from, next))
            .collect()
    }

    /// The module that has the constant `name` for the import path `path` of `from`, the module
    /// of the path or the one that it passes it on from; and whether the path gives it out.
    fn constant_at(&self, from: &str, path: &str, name: &str) -> Option<(&'a str, bool)> {
        let parts: Vec<String> = path.split('.').map(str::to_string).collect();
        let (owner, module) = self.target(from, &parts)?;
        if declares_const(&module.items, name) {
            return Some((owner, gives_out(owner, module, name)));
        }
        let mut found = self.follow(self.passed_on(owner, module), name, declares_const);
        let (one, _) = found.pop()?;
        found.is_empty().then_some((one, true))
    }

    /// The complete name of the constant `name` behind the word `word` of `from`, whose words are
    /// `words`: that of the module that the word means (`import_words`), as in a function body.
    pub(super) fn of_word(
        &self,
        from: &str,
        words: &Words,
        word: &str,
        name: &str,
    ) -> Option<String> {
        let had = RefCell::new(BTreeSet::new());
        let found = words.meant_given(word, |path| {
            let Some((owner, shown)) = self.constant_at(from, path, name) else {
                return (false, false);
            };
            if shown {
                had.borrow_mut().insert(super::key(owner, name));
            }
            (shown, !shown)
        });
        match found {
            Meant::One(path) => {
                let (owner, _) = self.constant_at(from, path, name)?;
                Some(super::key(owner, name))
            }
            // Two paths to one module are one constant.
            Meant::Two => {
                let mut had = had.into_inner();
                had.pop_first().filter(|_| had.is_empty())
            }
            Meant::Taken | Meant::Unknown => None,
        }
    }

    /// The modules whose constant `name` the imports of `from`, a module that declares none
    /// itself, give; in the order of their paths. A constant without `pub` counts only where no
    /// module gives the name out.
    pub(crate) fn constants(&self, from: &str, items: &[Node], name: &str) -> Vec<Found<'a>> {
        let found = self.givers(from, items, name, declares_const);
        let mut found = found.unwrap_or_default();
        found.retain(|(path, module)| had(path, module, name).0);
        let out = |(path, module): &Found| gives_out(path, module, name);
        if found.iter().any(out) {
            found.retain(out);
        }
        found
    }

    /// The complete name of the struct `name` as `from` means it: its own, else the one that
    /// the one module gives from which its imports have it. `None` leaves the name as it is.
    pub(super) fn structure(&self, from: &str, items: &[Node], name: &str) -> Option<String> {
        let mine = |item: &Node| matches!(item, Node::StructDef { name: own, .. } if own == name);
        if items.iter().any(mine) {
            return Some(super::key(from, name));
        }
        let alias = |item: &Node| matches!(item, Node::TypeAlias { name: own, .. } if own == name);
        if declares_struct(items, name) || items.iter().any(alias) {
            return None;
        }
        match self.givers(from, items, name, declares_struct)?[..] {
            [(giver, _)] if giver != "std" => Some(super::key(giver, name)),
            _ => None,
        }
    }

    /// Can the call `name` in `from` mean a function that an `extern` block or an import of it
    /// gives? Also `true` when an import names no known module.
    pub(crate) fn function(&self, from: &str, items: &[Node], name: &str) -> bool {
        declares_function(items, name)
            || self
                .givers(from, items, name, declares_function)
                .is_none_or(|found| !found.is_empty())
    }
}
