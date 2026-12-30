// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two program modules with a function of one name, where each call from outside is written with
//! its module. The function that no call means gets internal linkage, so the program links.
//!
//! The rule stays with what it can tell for certain. One call without a module, one word that
//! does not say its module, or one module that calls its own function and the other one by the
//! same name: then both stay global, and the link fails as before. A `pub` function of the
//! program yields only in an executable and only to the one function that the calls mean; a
//! function that `#[bimap]` made yields also where nothing calls the name from outside.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::{LinkSurface, LinkagePlan, ModuleNames, NameIndex, Unit};
use crate::ast::{Module, Node};
use crate::parser::import_words;

/// How one module calls and gives functions.
#[derive(Default)]
pub(super) struct Calls {
    /// The names that are called with a module, each with the words written before it.
    written: BTreeMap<String, BTreeSet<String>>,
    /// The names that are also called without a module, or as a method.
    bare: BTreeSet<String>,
    /// What the module says about its words.
    words: import_words::Words,
    /// The program modules that the calls of a contested name mean (`link_names`).
    bound: BTreeMap<String, BTreeSet<String>>,
    /// The `pub` functions that the module gives; `true` for one that `#[bimap]` made.
    given: BTreeMap<String, bool>,
    /// The `pub` functions that an attribute keeps out of `given`.
    held_back: BTreeSet<String>,
    /// The paths of all its imports.
    imports: Vec<String>,
    /// The paths of its `pub import` lines: it may give on a name that it does not declare.
    passes: Vec<String>,
}

impl Calls {
    pub(super) fn of(module: &Module) -> Self {
        let mut out = Self::default();
        let mut listed = BTreeSet::new();
        let words = module.spelling.call_qualifiers.iter();
        let words: BTreeMap<(usize, usize), &String> = words
            .map(|(span, word)| ((span.start(), span.end()), word))
            .collect();
        for item in &module.items {
            crate::type_checker::nerve_walk::walk(item, &mut |node| match node {
                Node::Call { callee, span, .. } => match words.get(&(span.start(), span.end())) {
                    Some(word) if !callee.contains([':', '.']) => {
                        let of_name = out.written.entry(callee.clone()).or_default();
                        of_name.insert(word.replace("::", "."));
                    }
                    _ => {
                        let last = callee.rsplit([':', '.']).next().unwrap_or(callee);
                        out.bare.insert(last.to_string());
                    }
                },
                Node::MethodCall { method, .. } => {
                    out.bare.insert(method.clone());
                }
                Node::Export { names, .. } => listed.extend(names.iter().cloned()),
                Node::Import { path, public, .. } => {
                    out.imports.push(path.join("."));
                    if *public {
                        out.passes.push(path.join("."));
                    }
                }
                _ => {}
            });
        }
        out.words = import_words::Words::of(module);
        out.give(&module.items, &listed);
        out
    }

    /// The `pub` functions of `items` that the module's `export` lists, if any, also name.
    fn give(&mut self, items: &[Node], listed: &BTreeSet<String>) {
        for item in items {
            match item {
                Node::FnDef(fd, _) => {
                    let made = fd.attrs.iter().any(crate::parser::expand_bimap::is_made);
                    let free = fd.attrs.iter().all(|a| {
                        super::exports_nothing(&a.name) || crate::parser::expand_bimap::is_made(a)
                    });
                    let shown = listed.is_empty() || listed.contains(&fd.name);
                    if fd.is_pub && free && shown && fd.name != "main" {
                        self.given.insert(fd.name.clone(), made);
                    } else if fd.is_pub && shown {
                        self.held_back.insert(fd.name.clone());
                    }
                }
                Node::Block { stmts, .. } => self.give(stmts, listed),
                _ => {}
            }
        }
    }

    /// May a `pub import` of this module give `name` on? Only a path whose module is known,
    /// does not give the name and passes nothing on answers no.
    fn may_pass(&self, name: &str, units: &[Unit]) -> bool {
        self.passes.iter().any(|path| {
            unit_of(units, path).is_none_or(|k| {
                let names = &units[k].names;
                names.calls.given.contains_key(name)
                    || names.calls.held_back.contains(name)
                    || names.exported.contains(name)
                    || !names.calls.passes.is_empty()
            })
        })
    }

    /// The program module whose `name` the written `word` means (`import_words`); `None`
    /// also where a module of the word is unknown or may give the name on.
    fn module(&self, word: &str, name: &str, units: &[Unit]) -> Option<usize> {
        let unsure = Cell::new(false);
        let at = |path: &str| {
            let found = unit_of(units, path);
            let silent = found.is_none_or(|j| {
                let names = &units[j].names;
                !names.calls.given.contains_key(name)
                    && (names.calls.may_pass(name, units)
                        || names.calls.held_back.contains(name)
                        || names.exported.contains(name))
            });
            unsure.set(unsure.get() || silent);
            found.filter(|&j| units[j].names.calls.given.contains_key(name))
        };
        match self.words.meant(word, |path| at(path).is_some()) {
            import_words::Meant::One(path) if !unsure.get() => at(path),
            _ => None,
        }
    }
}

/// May the calls of `name` in the program module `j` mean a function without `pub` of another
/// module? Not those that mean std, and not a bare call where an import gives the name out or that
/// means the built-in, as several files have such a function (`bare_select::built_in_of_several`).
pub(super) fn may_mean(units: &[Unit], j: usize, name: &str) -> bool {
    let Unit { names, is_std, .. } = &units[j];
    let given = |path: &String| {
        let module = unit_of(units, path);
        module.is_some_and(|k| units[k].names.calls.given.contains_key(name))
    };
    let of_word = |path: &String| path.rsplit('.').next() == Some(name);
    let (calls, imports) = (&names.calls, || names.calls.imports.iter());
    let said = calls.written.contains_key(name) || imports().any(of_word);
    let shown = !said && imports().any(given);
    let built_in = || !said && built_in_of_several(units, j, name);
    !is_std && !names.of_std.contains(name) && !shown && !built_in()
}

/// Do several program modules have the function `name`, each without `pub`, and the compiler too?
/// The one that the module `j` imports alone keeps its calls.
fn built_in_of_several(units: &[Unit], j: usize, name: &str) -> bool {
    let of_name = |unit: &Unit| unit.names.defs.iter().find(|(of, _)| of == name).cloned();
    let program = units.iter().filter(|unit| !unit.is_std);
    let mut own = program.filter_map(of_name);
    let imported = || {
        let paths: BTreeSet<&String> = units[j].names.calls.imports.iter().collect();
        let modules = paths.into_iter().filter_map(|path| unit_of(units, path));
        modules.filter(|&k| of_name(&units[k]).is_some()).count()
    };
    crate::type_checker::resolve::compiler_answers(name)
        && own.clone().nth(1).is_some()
        && own.all(|(_, private)| private)
        && imported() != 1
}

/// Does std, or a call of a name that the compiler answers, use the symbol `name` from outside,
/// where no call of a program module means this function?
pub(super) fn other_calls(units: &[Unit], foreign: &[usize], pulled: &[bool], name: &str) -> bool {
    let built_in = crate::type_checker::resolve::BARE_BUILTINS.contains(&name);
    let uses = |j: usize| if units[j].is_std { pulled[j] } else { built_in };
    foreign.iter().any(|&j| uses(j))
}

/// Note which calls of the source `module` mean a function of the program: such a call is a
/// reference to it, also where `of_std` counted the bare name for std.
pub(super) fn bind(
    mut names: ModuleNames,
    module: &Module,
    path: &Path,
    is_std: bool,
) -> ModuleNames {
    if !is_std {
        names.calls.bound = crate::project::link_names::program_calls(module, path);
        let bound = &names.calls.bound;
        names.of_std.retain(|name| !bound.contains_key(name));
    }
    names
}

/// The calls of a name all mean one program module: each other function of the name, which its
/// own module does not call so, gets internal linkage, so that the calls reach the one. A
/// reference that does not say its function leaves all as they are, and the link fails.
fn yield_to_bound(
    units: &[Unit],
    index: &NameIndex<'_>,
    link: &LinkSurface<'_>,
    native_refs: &BTreeSet<String>,
    plan: &mut LinkagePlan,
) {
    let program = || units.iter().filter(|u| !u.is_std);
    for (&name, definers) in &index.definers {
        let bound = program().filter_map(|u| u.names.calls.bound.get(name));
        let bound: BTreeSet<Option<usize>> = bound.flatten().map(|m| unit_of(units, m)).collect();
        let Some(Some(one)) = bound.first().copied().filter(|_| bound.len() == 1) else {
            continue;
        };
        let unsaid = index.foreign(name).iter().any(|&j| {
            let names = &units[j].names;
            !units[j].is_std
                && !names.calls.bound.contains_key(name)
                && !names.of_std.contains(name)
        });
        if unsaid || !definers.contains(&one) || name == "main" || native_refs.contains(name) {
            continue;
        }
        for &i in definers {
            let names = &units[i].names;
            if i == one || units[i].is_std || names.calls.bound.contains_key(name) {
                continue;
            }
            let exported = link
                .shared_exports
                .is_some_and(|c_abi| c_abi.contains(name) || names.exported.contains(name));
            let yields = match names.calls.given.get(name) {
                Some(_) => link.shared_exports.is_none(),
                None => names.defs.iter().any(|(n, c)| n == name && *c),
            };
            if yields && !exported {
                let of_unit = plan.entry(units[i].key.clone()).or_default();
                of_unit.insert(name.to_string());
            }
        }
    }
}

/// The one program source whose path ends in the segments of the import `path`; of several,
/// the one whose path from the common folder of the sources is exactly those.
fn unit_of(units: &[Unit], path: &str) -> Option<usize> {
    let tail: PathBuf = path.split('.').skip_while(|s| *s == "crate").collect();
    let program = || units.iter().enumerate().filter(|(_, u)| !u.is_std);
    let mut found = program().filter(|(_, u)| of_source(&u.key).ends_with(&tail));
    let (one, _) = found.next()?;
    if found.next().is_none() {
        return Some(one);
    }
    let mut folders = program().map(|(_, u)| {
        let mut folder = of_source(&u.key);
        folder.pop();
        folder
    });
    let first = folders.next()?;
    let root = folders.fold(first, |mut root, folder| {
        while !folder.starts_with(&root) && root.pop() {}
        root
    });
    let exact = root.join(&tail);
    let mut found = program().filter(|(_, u)| of_source(&u.key) == exact);
    found.next().map(|(j, _)| j)
}

/// The segments of a source: a file path without `.mind`, or those of a module name.
fn of_source(key: &Path) -> PathBuf {
    match key.to_str() {
        Some(name) if !name.ends_with(".mind") => name.split('.').collect(),
        _ => key.with_extension(""),
    }
}

/// The modules that the calls of `name` from other modules mean; `None` when one call does not say.
fn meant_modules(units: &[Unit], name: &str) -> Option<BTreeSet<usize>> {
    let mut meant = BTreeSet::new();
    for (i, unit) in units.iter().enumerate().filter(|(_, u)| !u.is_std) {
        let own = unit.names.defined.contains(name);
        let calls = &unit.names.calls;
        if !own && calls.bare.contains(name) {
            return None;
        }
        for word in calls.written.get(name).into_iter().flatten() {
            let j = calls.module(word, name, units)?;
            // Lowering gives a module its own function for the bare name.
            if own && j != i {
                return None;
            }
            if !own {
                meant.insert(j);
            }
        }
    }
    Some(meant)
}

/// Add to `plan` the functions that yield because no call means them (see the module docs).
pub(super) fn yield_unmeant(
    units: &[Unit],
    index: &NameIndex<'_>,
    link: &LinkSurface<'_>,
    plan: &mut LinkagePlan,
) {
    let Some(native_refs) = link.native_refs else {
        return;
    };
    yield_to_bound(units, index, link, native_refs, plan);
    for (&name, definers) in &index.definers {
        let global: Vec<usize> = definers
            .iter()
            .copied()
            .filter(|&i| {
                !plan
                    .get(&units[i].key)
                    .is_some_and(|set| set.contains(name))
            })
            .collect();
        // Std and the runtime have rules of their own (`link_names`), and a native object calls by
        // name.
        let of_std = definers
            .iter()
            .chain(index.foreign(name))
            .any(|&i| units[i].is_std)
            || crate::project::link_names::runtime_call(name.to_string()) != name;
        if global.len() < 2 || of_std || name == "main" || native_refs.contains(name) {
            continue;
        }
        let Some(meant) = meant_modules(units, name).filter(|meant| meant.len() < 2) else {
            continue;
        };
        for i in global {
            let names = &units[i].names;
            let exported = link
                .shared_exports
                .is_some_and(|c_abi| c_abi.contains(name) || names.exported.contains(name));
            let yields = match names.calls.given.get(name) {
                Some(true) => true,
                Some(false) => !meant.is_empty() && link.shared_exports.is_none(),
                None => !meant.is_empty() && names.defs.iter().any(|(n, c)| n == name && *c),
            };
            if yields && !exported && !meant.contains(&i) {
                let of_unit = plan.entry(units[i].key.clone()).or_default();
                of_unit.insert(name.to_string());
            }
        }
    }
}
