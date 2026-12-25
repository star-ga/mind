// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that the module table makes visible to the module being analysed.

use std::cell::OnceCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use crate::ast::{Module, TypeAnn};
use crate::qualified_enums::{ModuleGuard, current_module_path, import_named, type_of_owner};
use crate::type_checker::cross_module_types::seen::{self, Owned, Seen};

use super::super::{enums, typed};

pub(super) struct Visible {
    /// The module that reads the types.
    reader: Option<String>,
    /// The modules that a qualifier of the module names.
    libs: BTreeSet<String>,
    made: OnceCell<Made>,
}

struct Made {
    seen: Rc<Seen>,
    /// The functions of each module of `libs`: `lib.f` stays one where the bare `f` means another
    /// function or none.
    given: Vec<Rc<Vec<Owned>>>,
}

impl Visible {
    /// What the current `module` sees.
    pub(super) fn of(module: &Module) -> Self {
        let names = enums::qualifiers(module);
        let libs = names.values().filter_map(|written| import_named(written));
        Self {
            reader: current_module_path(),
            libs: libs.collect(),
            made: OnceCell::new(),
        }
    }

    fn made(&self) -> &Made {
        self.made.get_or_init(|| {
            let _module = self.reader.as_ref().map(ModuleGuard::install);
            Made {
                seen: seen::fns(),
                given: self.libs.iter().map(|lib| seen::given_by(lib)).collect(),
            }
        })
    }

    /// The function that `name` names: `f`, or `lib.f`.
    pub(super) fn find(&self, name: &str) -> Option<&Owned> {
        let Made { seen, given } = self.made();
        let mut given = given.iter().flat_map(|lib| lib.iter());
        match name.rsplit_once('.') {
            Some((module, name)) => (seen.get(name))
                .filter(|(owner, _)| owner == module)
                .or_else(|| given.find(|(owner, f)| owner == module && f.name == name)),
            None => (seen.get(name)).or_else(|| given.find(|(_, f)| f.name == name)),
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
