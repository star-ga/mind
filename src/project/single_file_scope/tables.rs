// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The tables of the sources of a scope. The files of one package have the same ones: a check of
//! many of them makes them one time.
//!
//! The entry stands first in its scope. That place decides only for a bare name that two modules
//! declare: which struct a bare name keeps, and which constant. So a file shares the tables that are
//! made in the order of the module paths when no other module declares one of its names, and when its
//! scope resolves each import of each module as theirs does. Any other file has its own ones.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;

use super::CapturedSource;
use crate::ast::{Module, Node};
use crate::ir::GlobalEnums;
use crate::project::active_module_table::{ResolvedImportMap, ResolvedImportsGuard};
use crate::project::module_table::{ModuleTable, build_shared_table};
use crate::project::one_read::Shared;
use crate::project::{build_global_enums, build_project_consts, stdlib::shared_stdlib_modules_of};

type Modules = Vec<(String, Shared)>;

pub(super) struct Tables {
    /// The std modules that the sources load.
    std: Modules,
    /// The sources in the order of the module paths.
    sources: BTreeMap<String, Shared>,
    /// How many sources and std modules declare each bare name whose first or last declaration
    /// counts.
    declared: BTreeMap<String, usize>,
    resolved: ResolvedImportMap,
    pub(super) table: ModuleTable,
    /// Without the program that an entry links (`string_equality::project`).
    pub(super) enums: Arc<GlobalEnums>,
    pub(super) consts: BTreeMap<String, Node>,
    /// See [`super::link_import_map`].
    collisions: OnceCell<ResolvedImportMap>,
}

/// The last tables that a run made in the order of the module paths.
pub(super) type Kept = RefCell<Option<Rc<Tables>>>;

impl Tables {
    /// The tables of `sources`, the entry first, whose imports are `resolved`.
    pub(super) fn of(
        sources: &[CapturedSource],
        resolved: &ResolvedImportMap,
        kept: Option<&Kept>,
    ) -> Rc<Self> {
        let entry = &sources[0];
        let Some(kept) = kept else {
            return Rc::new(Self::made(in_order(sources), resolved));
        };
        let known = kept.borrow().clone();
        let known = known.filter(|known| known.are_of(sources, resolved));
        let shared = known.unwrap_or_else(|| {
            let mut all = in_order(sources);
            all.sort_by(|(a, _), (b, _)| a.cmp(b));
            Rc::new(Self::made(all, resolved))
        });
        *kept.borrow_mut() = Some(shared.clone());
        if shared.has_alone(entry) {
            return shared;
        }
        Rc::new(Self::made(in_order(sources), resolved))
    }

    fn made(sources: Modules, resolved: &ResolvedImportMap) -> Self {
        let std = shared_stdlib_modules_of(&sources);
        let parsed: Modules = std.iter().chain(&sources).cloned().collect();
        let table = build_shared_table(&parsed);
        // Cross-module const values for lowering. A name two modules define with
        // different values is left out of the table (`build_project_consts`), so
        // lowering never inlines the wrong owner's value; owner-qualified
        // references (`left.VALUE`) still check and evaluate.
        let (consts, _) = build_project_consts(&table, Some(resolved), &parsed);
        // Build qualified type visibility with the same owner bindings used by
        // native linking; raw basenames are insufficient for a root-level entry.
        let _resolved = ResolvedImportsGuard::install(resolved.clone());
        let enums = build_global_enums(&parsed).into();
        let mut declared = BTreeMap::<String, usize>::new();
        for (_, module) in &parsed {
            for name in bare_names(module) {
                *declared.entry(name.to_string()).or_default() += 1;
            }
        }
        Self {
            std,
            sources: sources.into_iter().collect(),
            declared,
            resolved: resolved.clone(),
            table,
            enums,
            consts,
            collisions: OnceCell::new(),
        }
    }

    /// Are these the tables of the same trees under the same paths, with the same imports?
    fn are_of(&self, sources: &[CapturedSource], resolved: &ResolvedImportMap) -> bool {
        let same = |source: &CapturedSource| {
            let known = self.sources.get(source.module_path());
            known.is_some_and(|known| known.is(&source.module))
        };
        self.sources.len() == sources.len()
            && sources.iter().all(same)
            && self.resolved == *resolved
    }

    /// Does no other module declare a bare name of `entry`?
    fn has_alone(&self, entry: &CapturedSource) -> bool {
        let mut names = bare_names(entry.module()).into_iter();
        names.all(|name| self.declared.get(name) == Some(&1))
    }

    /// The std modules, then `sources`.
    pub(super) fn modules(&self, sources: &[CapturedSource]) -> Modules {
        let sources = in_order(sources);
        self.std.iter().cloned().chain(sources).collect()
    }

    pub(super) fn collisions(&self) -> &ResolvedImportMap {
        let made = || {
            let sources = self.sources.iter();
            let sources = sources.map(|(path, module)| (path.clone(), module.clone()));
            super::link_import_map(&sources.collect::<Modules>())
        };
        self.collisions.get_or_init(made)
    }
}

fn in_order(sources: &[CapturedSource]) -> Modules {
    let modules = sources.iter();
    let modules = modules.map(|source| (source.module_path().to_string(), source.shared()));
    modules.collect()
}

/// The types and the module-level values that `module` declares.
fn bare_names(module: &Module) -> BTreeSet<&str> {
    let mut names = BTreeSet::new();
    let mut pending: Vec<&Node> = module.items.iter().collect();
    while let Some(item) = pending.pop() {
        match item {
            Node::Block { stmts, .. } => pending.extend(stmts),
            Node::StructDef { name, .. }
            | Node::EnumDef { name, .. }
            | Node::TypeAlias { name, .. }
            | Node::Const { name, .. }
            | Node::ExternConst { name, .. }
            | Node::Let { name, .. } => _ = names.insert(name.as_str()),
            _ => {}
        }
    }
    names
}

#[cfg(test)]
#[path = "tables_tests.rs"]
mod tests;
