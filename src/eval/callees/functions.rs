// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions of one table of callees: those that the table holds itself, then those that every
//! table of the file reads from one list.

use std::collections::BTreeMap;
use std::rc::Rc;

use super::Callee;
#[cfg(feature = "cross-module-imports")]
use super::lists;
use crate::ast::Module;
#[cfg(feature = "cross-module-imports")]
use crate::ast::TypeAnn;
use crate::project::stdlib::imported_std_extras;
#[cfg(feature = "cross-module-imports")]
use crate::type_checker::cross_module_types::seen::{self, Owned, Seen};
use crate::type_checker::{StdFns, std_fns};

#[derive(Default)]
pub(super) struct Functions {
    own: BTreeMap<String, Callee>,
    /// Those of the bundled std, which every table of the same imports shares.
    bundled: Rc<StdFns>,
    #[cfg(feature = "cross-module-imports")]
    seen: Rc<Seen>,
    /// The results of `seen` that name the owner of a struct with several layouts in the project.
    #[cfg(feature = "cross-module-imports")]
    results: BTreeMap<String, TypeAnn>,
}

impl Functions {
    /// The functions that `module`, the current one with the path `reader`, sees of the others.
    /// Without a table of modules they are those of the bundled std.
    pub(super) fn of(module: &Module, reader: Option<&str>) -> Self {
        #[cfg(feature = "cross-module-imports")]
        if crate::project::active_module_table::with(|table| table.is_some()) {
            return Self::seen(reader);
        }
        let _ = reader;
        Self {
            bundled: std_fns(imported_std_extras(module)),
            ..Self::default()
        }
    }

    #[cfg(feature = "cross-module-imports")]
    fn seen(reader: Option<&str>) -> Self {
        let seen = seen::fns();
        let one_layout = crate::ir::with_global_enums(|g| g.owned_layouts.is_empty());
        let far = |(owner, _): &&Owned| !one_layout && reader != Some(owner);
        let of = |(owner, f): &Owned| {
            let written = f.ret_type.as_ref()?;
            let ty = super::owned(owner, written);
            (ty != *written).then(|| (f.name.clone(), ty))
        };
        let results = seen.iter().filter(far).filter_map(of).collect();
        Self {
            seen,
            results,
            ..Self::default()
        }
    }

    pub(super) fn insert(&mut self, name: String, callee: Callee) {
        self.own.insert(name, callee);
    }

    pub(super) fn contains_key(&self, name: &str) -> bool {
        #[cfg(feature = "cross-module-imports")]
        if self.seen.get(name).is_some() {
            return true;
        }
        self.own.contains_key(name) || self.bundled.contains_key(name)
    }

    pub(super) fn get(&self, name: &str) -> Option<Callee> {
        self.own.get(name).cloned().or_else(|| self.imported(name))
    }

    /// The function `name` of std or of another file.
    fn imported(&self, name: &str) -> Option<Callee> {
        if let Some(found) = self.bundled.get(name) {
            let (_, params, ret) = found.last.clone();
            return Some(Callee {
                params,
                ret,
                ..Callee::default()
            });
        }
        #[cfg(feature = "cross-module-imports")]
        return Some(self.callee(self.seen.get(name)?));
        #[cfg(not(feature = "cross-module-imports"))]
        None
    }

    pub(super) fn has(&self, name: &str, of: impl Fn(&Callee) -> bool) -> bool {
        self.get(name).as_ref().is_some_and(of)
    }

    /// The functions that the table holds itself, with their names.
    pub(super) fn own(&self) -> impl Iterator<Item = (&String, &Callee)> {
        self.own.iter()
    }

    /// Does the file see a function of another file of the program?
    pub(super) fn has_far(&self) -> bool {
        let far = |callee: &Callee| !callee.local && !super::of_std(callee);
        #[cfg(feature = "cross-module-imports")]
        let seen = {
            let far =
                |(owner, f): &Owned| !owner.starts_with("std.") && !self.own.contains_key(&f.name);
            self.seen.iter().any(far)
        };
        #[cfg(not(feature = "cross-module-imports"))]
        let seen = false;
        seen || self.own.values().any(far)
    }

    #[cfg(feature = "cross-module-imports")]
    fn callee(&self, (owner, f): &Owned) -> Callee {
        let named = self.results.get(&f.name).cloned();
        Callee {
            owner: Some(owner.clone()),
            params: f.param_types.clone(),
            ret: (named.as_ref().or(f.ret_type.as_ref())).map(lists::listed),
            ..Callee::default()
        }
    }
}
