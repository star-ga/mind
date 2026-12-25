// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The function of one module, or behind it, that a written call of a contested name means.

use super::super::ProgramFn;
use super::{Callee, Import, Walk};
use crate::ast::Node;
use crate::parser::import_words::Meant;
use crate::project::module_table::members::{behind, functions_given};
use crate::project::stdlib::{IMPLICIT_STD_MODULES, bundled_module_ast};
use crate::type_checker::qualified_imports::Member;

/// The path and the module of an import. `import main;` names the root file, which the program
/// links as `crate`: a std function of the name would else answer for `main.f()`.
fn linked(import: &Import) -> (&str, &str) {
    match (import.path.as_str(), import.module.as_str()) {
        ("main", "main" | "crate") => ("crate", "crate"),
        (path, module) => (path, module),
    }
}

impl Walk<'_> {
    /// The function `name` of the module `module`, private ones of the program included.
    pub(super) fn member(&self, module: &str, name: &str) -> Option<Callee> {
        let std = self.names.std.get(name).into_iter().flatten();
        if let Some(module) = std.copied().find(|m| *m == module) {
            let sig = super::super::std_signature(module, name)?;
            return Some(Callee {
                symbol: self.names.std_symbol(module, name),
                found: Some((module.to_string(), sig)),
            });
        }
        let program = self.names.program.get(name)?;
        program.iter().find(|f| f.module == module).map(|f| Callee {
            symbol: name.to_string(),
            found: Some((f.module.clone(), f.signature.clone())),
        })
    }

    /// The function that `word.name` means: the one module of the word (`import_words`).
    pub(super) fn of_word(&self, word: &str, name: &str) -> Option<Callee> {
        let at = |path: &str| self.imports.iter().find(|i| i.path == path);
        let program = self.names.program.get(name).map_or(&[][..], Vec::as_slice);
        let std = self.names.std.get(name).map_or(&[][..], Vec::as_slice);
        // Whether the module of a path gives the name out, and whether it has it and keeps it.
        let asks = |path: &str| {
            let Some((path, module)) = at(path).map(linked) else {
                return (false, false);
            };
            let own = |given: bool| {
                let mut all = program.iter();
                all.any(|f| f.module == module && f.given == given)
            };
            let std = std.contains(&module);
            let given = own(true) || std || !self.given_on(path, name).is_empty();
            // One behind a plain import is kept too: `mindc test` takes it there.
            let behind = || {
                let found = self.behind(path, name).and_then(|c| c.found);
                found.is_some_and(|(module, _)| self.names.modules.contains(&module))
            };
            (given, own(false) || behind())
        };
        let Meant::One(path) = self.words.meant_given(word, asks) else {
            return None;
        };
        let (path, module) = linked(at(path)?);
        let own = self.member(module, name);
        own.or_else(|| self.behind(path, name))
    }

    /// The modules whose function `name` the module of `import` gives on, without those of the
    /// program that keep it to themselves.
    pub(super) fn given_on(&self, import: &str, name: &str) -> Vec<String> {
        let program = self.names.program.get(name).map_or(&[][..], Vec::as_slice);
        let kept = |module: &String| program.iter().any(|f| f.module == *module && !f.given);
        let mut found = functions_given(import, name);
        found.retain(|module| !kept(module));
        found.into_iter().collect()
    }

    /// The function `name` behind the module of `import`, which has none itself: the check
    /// accepted the call by the same rule.
    pub(super) fn behind(&self, import: &str, name: &str) -> Option<Callee> {
        // What it gives on stands before all that it only imports for its own calls.
        let shown = self.given_on(import, name).into_iter().next();
        let given = shown.or_else(|| functions_given(import, name).pop_first());
        if let Some(found) = given.and_then(|module| self.member(&module, name)) {
            return Some(found);
        }
        let key = (name.to_string(), Member::Function);
        let (module, _) = behind(import, None).remove(&key)?;
        if module.starts_with("std.") {
            return self.member(&module, name);
        }
        let end = |f: &&ProgramFn| f.module.rsplit('.').next() == Some(module.as_str());
        let owner = self.names.program.get(name)?.iter().find(end)?;
        self.member(&owner.module, name)
    }
}

/// The number of parameters of the `extern "C"` function `name` of a std module: the only
/// declaration that a function of the runtime alone has.
pub(super) fn c_arity(name: &str) -> Option<usize> {
    fn of(items: &[Node], name: &str) -> Option<usize> {
        items.iter().find_map(|item| match item {
            Node::ExternBlock { fns, .. } => {
                let found = fns.iter().find(|f| f.name == name);
                found.map(|f| f.params.len())
            }
            Node::Block { stmts, .. } => of(stmts, name),
            _ => None,
        })
    }
    let mut modules = IMPLICIT_STD_MODULES.iter();
    modules.find_map(|module| of(&bundled_module_ast(module)?.items, name))
}
