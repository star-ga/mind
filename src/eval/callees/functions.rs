// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions of one table of callees: those that the table holds itself, then those that every
//! table of the file reads from one list.

use std::collections::BTreeMap;
#[cfg(feature = "cross-module-imports")]
use std::rc::Rc;

use super::super::slice_abi::lists;
use super::Callee;
use crate::ast::Module;
#[cfg(feature = "cross-module-imports")]
use crate::ast::TypeAnn;
use crate::type_checker::bundled_std_fn_signatures;
#[cfg(feature = "cross-module-imports")]
use crate::type_checker::cross_module_types::seen::{self, Owned, Seen};

#[derive(Default)]
pub(super) struct Functions {
    own: BTreeMap<String, Callee>,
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
        let bundled = bundled_std_fn_signatures(module).cloned();
        let of_std = |(name, params, ret): (_, Vec<_>, Option<_>)| {
            let callee = Callee {
                params: lists::all(&params),
                ret: ret.as_ref().map(lists::listed),
                ..Callee::default()
            };
            (name, callee)
        };
        Self {
            own: bundled.map(of_std).collect(),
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
            own: BTreeMap::new(),
            seen,
            results,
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
        self.own.contains_key(name)
    }

    pub(super) fn get(&self, name: &str) -> Option<Callee> {
        let own = self.own.get(name).cloned();
        #[cfg(feature = "cross-module-imports")]
        let own = own.or_else(|| Some(self.callee(self.seen.get(name)?)));
        own
    }

    pub(super) fn has(&self, name: &str, of: impl Fn(&Callee) -> bool) -> bool {
        self.get(name).as_ref().is_some_and(of)
    }

    /// Every name with its callee.
    pub(super) fn all(&self) -> impl Iterator<Item = (&str, Callee)> {
        let own = self
            .own
            .iter()
            .map(|(name, own)| (name.as_str(), own.clone()));
        #[cfg(feature = "cross-module-imports")]
        let own = {
            let far = self.seen.iter();
            let far = far.filter(|(_, f)| !self.own.contains_key(&f.name));
            own.chain(far.map(|found| (found.1.name.as_str(), self.callee(found))))
        };
        own
    }

    #[cfg(feature = "cross-module-imports")]
    fn callee(&self, (owner, f): &Owned) -> Callee {
        let named = self.results.get(&f.name).cloned();
        Callee {
            owner: Some(owner.clone()),
            params: lists::all(&f.param_types),
            ret: (named.as_ref().or(f.ret_type.as_ref())).map(lists::listed),
            ..Callee::default()
        }
    }
}
