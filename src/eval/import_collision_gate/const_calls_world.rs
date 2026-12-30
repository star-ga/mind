// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The modules that a constant's calls pass through, and what a name means in each.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{FnDefData, Module, Node, Span};
use crate::project::active_module_table::owned_consts::given::gives_out;
use crate::project::one_read::Tree;
use crate::test::std_import_fns::std_link_set::{AMBIENT_STD, runtime_stands_first};
use crate::type_checker::nerve_walk;

/// The top-level declarations of one module.
pub(super) struct Unit<'a> {
    pub(super) module: &'a Module,
    pub(super) fns: BTreeMap<&'a str, &'a FnDefData>,
    pub(super) consts: BTreeMap<&'a str, &'a Node>,
    /// The written path, the alias and `pub` of each import.
    imports: Vec<(&'a [String], Option<&'a str>, bool)>,
    qualified: BTreeMap<(usize, usize), &'a str>,
    /// The places of each call by its name, found when first asked for.
    calls: OnceCell<BTreeMap<&'a str, Vec<Span>>>,
}

impl<'a> Unit<'a> {
    fn of(module: &'a Module) -> Self {
        let written = module.spelling.call_qualifiers.iter();
        let mut unit = Unit {
            module,
            fns: BTreeMap::new(),
            consts: BTreeMap::new(),
            imports: Vec::new(),
            qualified: written
                .map(|(at, word)| ((at.start(), at.end()), word.as_str()))
                .collect(),
            calls: OnceCell::new(),
        };
        unit.add(&module.items);
        unit
    }

    fn calls(&self) -> &BTreeMap<&'a str, Vec<Span>> {
        self.calls.get_or_init(|| {
            let mut found: BTreeMap<&'a str, Vec<Span>> = BTreeMap::new();
            for item in &self.module.items {
                nerve_walk::walk(item, &mut |node| {
                    if let Node::Call { callee, span, .. } = node {
                        found.entry(callee).or_default().push(*span);
                    }
                });
            }
            found
        })
    }

    fn add(&mut self, items: &'a [Node]) {
        for item in items {
            match item {
                Node::FnDef(fd, _) => drop(self.fns.insert(&fd.name, fd)),
                Node::Const { name, value, .. } => drop(self.consts.insert(name, value)),
                Node::Import {
                    path,
                    alias,
                    public,
                    ..
                } => self.imports.push((path, alias.as_deref(), *public)),
                Node::Block { stmts, .. } => self.add(stmts),
                _ => {}
            }
        }
    }

    /// The word that is written before the name at `span`.
    pub(super) fn qualifier(&self, span: Span) -> Option<&'a str> {
        self.qualified.get(&(span.start(), span.end())).copied()
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Kind {
    Fn,
    Const,
}

fn has(unit: &Unit, kind: Kind, name: &str) -> bool {
    match kind {
        Kind::Fn => unit.fns.contains_key(name),
        Kind::Const => unit.consts.contains_key(name),
    }
}

fn is_std(path: &str) -> bool {
    path.starts_with("std.")
}

/// The project's modules, the module that is compiled, and the std modules they import.
pub(super) struct World<'a> {
    pub(super) units: BTreeMap<String, Unit<'a>>,
    pub(super) reader: String,
}

impl<'a> World<'a> {
    pub(super) fn new(
        project: &'a [(String, impl Tree)],
        reader: String,
        items: &'a Module,
    ) -> Self {
        let mut units: BTreeMap<String, Unit<'a>> = project
            .iter()
            .map(|(path, module)| (path.clone(), Unit::of(module.borrow())))
            .collect();
        units.insert(reader.clone(), Unit::of(items));
        let mut pending: Vec<String> = units.keys().cloned().collect();
        while let Some(path) = pending.pop() {
            let wanted: Vec<String> = units.get(&path).map_or_else(Vec::new, |unit| {
                let paths = unit.imports.iter().map(|(path, ..)| path.join("."));
                paths.filter(|path| is_std(path)).collect()
            });
            for std in wanted {
                // A `use std.m.item` names the module one part up.
                let parent = std.rsplit_once('.').map(|(head, _)| head.to_string());
                for name in [Some(std), parent].into_iter().flatten() {
                    let found = crate::project::stdlib::bundled_module_ast(&name);
                    if let (Some(module), false) = (found, units.contains_key(&name)) {
                        units.insert(name.clone(), Unit::of(module));
                        pending.push(name);
                    }
                }
            }
        }
        World { units, reader }
    }

    /// The module that the path `path`, written in `from`, names.
    pub(super) fn target(&self, from: &str, path: &[String]) -> Option<&str> {
        let found = crate::project::active_module_table::resolve_import(Some(from), path);
        let joined = path.join(".");
        let exact = found.and_then(|found| self.units.get_key_value(&found));
        if let Some((key, _)) = exact.or_else(|| self.units.get_key_value(&joined)) {
            return Some(key);
        }
        let end = format!(".{joined}");
        let mut same = self.units.keys().filter(|key| key.ends_with(&end));
        let Some(first) = same.next() else {
            // `import main;` names the root file.
            let root = self.units.get_key_value("crate");
            return root
                .filter(|_| path == ["main"])
                .map(|(key, _)| key.as_str());
        };
        same.next().is_none().then_some(first.as_str())
    }

    /// The modules that declare `name` as `from` means it: itself, else the ones behind the
    /// imports that the written `word` selects, followed through `pub import`.
    pub(super) fn declaring(
        &self,
        from: &str,
        name: &str,
        word: Option<&str>,
        kind: Kind,
    ) -> Vec<&str> {
        let Some((from, unit)) = self.units.get_key_value(from) else {
            return Vec::new();
        };
        if word.is_none() && has(unit, kind, name) {
            return vec![from.as_str()];
        }
        let word = word.map(|word| word.replace("::", "."));
        let mut pending = Vec::new();
        for (path, alias, _) in &unit.imports {
            let joined = path.join(".");
            let selected = word.as_deref().is_none_or(|word| {
                *alias == Some(word) || joined == word || path.last().is_some_and(|l| l == word)
            });
            if !selected {
                continue;
            }
            if let Some(target) = self.target(from, path) {
                pending.push(target);
            } else if path.last().is_some_and(|item| item == name) {
                pending.extend(self.target(from, &path[..path.len() - 1]));
            }
        }
        if pending.is_empty() {
            // A qualifier that is no import: the module whose path ends with it.
            if let Some(word) = &word {
                pending.extend(self.target(from, std::slice::from_ref(word)));
            }
        }
        let mut found = Vec::new();
        let mut seen = BTreeSet::new();
        while let Some(path) = pending.pop() {
            let Some(unit) = self.units.get(path) else {
                continue;
            };
            if !seen.insert(path) {
                continue;
            }
            if has(unit, kind, name) {
                found.push(path);
                continue;
            }
            let given = unit.imports.iter().filter(|(_, _, public)| *public);
            pending.extend(given.filter_map(|(next, ..)| self.target(path, next)));
        }
        // A function or constant of the project stands before one of std.
        if found.iter().any(|path| !is_std(path)) {
            found.retain(|path| !is_std(path));
        }
        found.sort_unstable();
        found
    }

    /// The modules whose constant `name` `from` can read. Of several, those that give it out; a
    /// private one counts only where no module gives the name.
    pub(super) fn giving(&self, from: &str, name: &str, word: Option<&str>) -> Vec<&str> {
        let mut found = self.declaring(from, name, word, Kind::Const);
        if found.len() > 1 {
            let out = |path: &&str| gives_out(path, self.units[*path].module, name);
            if found.iter().any(out) {
                found.retain(out);
            }
        }
        found
    }

    /// The module whose function the call `name`, written in `from`, means.
    pub(super) fn meaning(&self, from: &str, name: &str, span: Span) -> Option<&str> {
        let word = self.units.get(from).and_then(|unit| unit.qualifier(span));
        let found = self.declaring(from, name, word, Kind::Fn);
        // Of several, one that is shown.
        let shown = |path: &&&str| self.units[**path].fns[name].is_pub;
        found.iter().find(shown).or_else(|| found.first()).copied()
    }

    /// Can the linker give a call from another module to the function `name` of `path`? A
    /// private function of a name that two modules have stays inside its object.
    fn open(&self, path: &str, name: &str) -> bool {
        let fd = self.units[path].fns[name];
        fd.is_pub
            || name == "main"
            || (fd.attrs.iter()).any(|a| !["test", "deterministic", "q16"].contains(&&*a.name))
            || self.units.iter().any(|(from, unit)| {
                // A call that names its module reaches the function of that module only.
                let reaches = |at: &Span| {
                    unit.qualifier(*at).is_none()
                        || self
                            .meaning(from, name, *at)
                            .is_none_or(|meant| meant == path)
                };
                !unit.fns.contains_key(name)
                    && unit
                        .calls()
                        .get(name)
                        .is_some_and(|at| at.iter().any(reaches))
            })
    }

    /// The modules whose function the lowered call `name` of a constant can reach from the
    /// reader, where the constant's module means the one of `meant`.
    pub(super) fn bound(&self, name: &str, meant: &str) -> Vec<&str> {
        let own = self.units.get_key_value(&self.reader);
        if let Some((reader, _)) = own.filter(|(_, unit)| unit.fns.contains_key(name)) {
            return vec![reader.as_str()];
        }
        // The call in a constant is in no line of the reader: a name that the runtime gives
        // means the runtime there, whatever function of that name the program has.
        if AMBIENT_STD.contains(&meant) && runtime_stands_first(name) {
            return Vec::new();
        }
        // A std function yields its link name to any function of the program.
        let all = is_std(meant);
        let others = self
            .units
            .iter()
            .filter(|(path, unit)| !is_std(path) && *path != meant && unit.fns.contains_key(name));
        others
            .map(|(path, _)| path.as_str())
            .filter(|path| all || self.open(path, name))
            .collect()
    }
}
