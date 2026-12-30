// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The calls of a followed line that go into another file of the project, and the calls there. A
//! name in that file means what it means there: only its own functions are looked up.

use crate::ast::{FnDefData, Node, TypeAnn};

use super::super::super::facts::{Fact, fn_key};
use super::super::super::written_numbers::tail;
use super::{Follow, OPEN, Scope, Typed, variant};

/// Is a value with `fact` one of the parameter type `ty`, which has the names of its own file?
fn is_of(ty: &TypeAnn, fact: &Fact) -> bool {
    match (ty, fact) {
        (TypeAnn::Named(name), Fact::Record(record)) => variant(name) == variant(record),
        (_, Fact::Record(_)) => false,
        _ => true,
    }
}

impl<'a> Follow<'a> {
    /// The call `callee` in a line of the module at `module`.
    pub(super) fn call_there(
        &mut self,
        module: usize,
        callee: &str,
        given: Vec<Typed<'a>>,
        scope: &mut Scope<'a>,
    ) -> Typed<'a> {
        let Some(function) = self.function_of(module, callee) else {
            Self::forget(scope);
            return OPEN;
        };
        let params = function.params.iter().zip(&given);
        let types = params.map(|(param, (_, fact))| match is_of(&param.ty, fact) {
            true => fact.clone(),
            false => Fact::Unknown,
        });
        self.enter((function, types.collect(), Some(module)), given, scope)
    }

    /// The one function `name` of the module at `module`.
    fn function_of(&self, module: usize, name: &str) -> Option<&'a FnDefData> {
        let mut all = self.modules[module].1.iter().filter_map(|item| match item {
            Node::FnDef(fd, _) if fn_key(&fd.name) == name => Some(&**fd),
            _ => None,
        });
        all.next().filter(|_| all.next().is_none())
    }

    /// The function `callee` of another module, with that module and the types of the parameters as
    /// they are here.
    pub(super) fn elsewhere(&self, callee: &str) -> Option<(usize, &'a FnDefData, Vec<Fact>)> {
        let name = tail(callee);
        let known = self.decls.project_fns.get(name).cloned().flatten();
        // A check of a folder has no list of the functions of its files.
        let types = known.or_else(|| self.decls.opaque_types(callee))?;
        let types = types.iter().map(|ty| self.decls.typed_fact(ty)).collect();
        let written = callee.strip_suffix(name)?.strip_suffix('.');
        #[cfg(feature = "cross-module-imports")]
        let owner = crate::project::active_module_table::lookup_visible_fn_owned(
            super::super::super::segments::entry_owner().as_deref(),
            name,
        )
        .and_then(|(module, _)| module);
        #[cfg(not(feature = "cross-module-imports"))]
        let owner: Option<String> = None;
        let named = |path: &str| match written {
            Some(module) => variant(path) == variant(module),
            None => owner.as_deref() == Some(path),
        };
        let modules = (0..self.modules.len()).filter(|at| named(self.modules[*at].0));
        let mut all = modules.filter_map(|at| Some((at, self.function_of(at, name)?)));
        let (module, function) = all.next().filter(|_| all.next().is_none())?;
        Some((module, function, types))
    }
}
