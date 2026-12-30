// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that the module table makes visible to the module being analysed.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::ast::{Module, TypeAnn};
use crate::project::active_module_table::one_name::{given_fn, visible_fn};
use crate::qualified_enums::{ModuleGuard, current_module_path, import_named, type_of_owner};
use crate::type_checker::cross_module_types::seen::Owned;

use super::super::{enums, typed};

pub(super) struct Visible {
    /// The module that reads the types.
    reader: Option<String>,
    /// The modules that a qualifier of the module names.
    libs: BTreeSet<String>,
    /// The answer for each name that was asked: a module calls few of the functions it sees.
    found: RefCell<BTreeMap<String, Option<Rc<Owned>>>>,
}

impl Visible {
    /// What the current `module` sees.
    pub(super) fn of(module: &Module) -> Self {
        let names = enums::qualifiers(module);
        let libs = names.values().filter_map(|written| import_named(written));
        Self {
            reader: current_module_path(),
            libs: libs.collect(),
            found: RefCell::default(),
        }
    }

    /// The function that `name` names: `f`, or `lib.f`.
    pub(super) fn find(&self, name: &str) -> Option<Rc<Owned>> {
        if let Some(known) = self.found.borrow().get(name) {
            return known.clone();
        }
        let found = self.search(name).map(Rc::new);
        let mut all = self.found.borrow_mut();
        all.insert(name.to_string(), found.clone());
        found
    }

    /// The functions of each module of `libs` count too: `lib.f` stays one where the bare `f` means
    /// another function or none.
    fn search(&self, name: &str) -> Option<Owned> {
        let _module = self.reader.as_ref().map(ModuleGuard::install);
        let reader = current_module_path();
        let mut libs = self.libs.iter();
        match name.rsplit_once('.') {
            Some((module, name)) => visible_fn(reader.as_deref(), name)
                .filter(|(owner, _)| owner == module)
                .or_else(|| given_fn(libs.find(|lib| *lib == module)?, name)),
            None => visible_fn(reader.as_deref(), name)
                .or_else(|| libs.find_map(|lib| given_fn(lib, name))),
        }
    }

    pub(super) fn params(&self, found: &Owned) -> Vec<TypeAnn> {
        let types = found.1.param_types.iter();
        types.map(|ty| self.spelled(ty, found)).collect()
    }

    pub(super) fn ret(&self, found: &Owned) -> Option<TypeAnn> {
        let ty = found.1.ret_type.as_ref();
        ty.map(|ty| self.spelled(ty, found))
    }

    /// `ty` as the declaration `found` writes it, spelled for the reading module.
    fn spelled(&self, ty: &TypeAnn, found: &Owned) -> TypeAnn {
        let (owner, function) = found;
        let ty = typed::opened(ty, &function.type_params);
        type_of_owner(&ty, owner, self.reader.as_deref())
    }
}
