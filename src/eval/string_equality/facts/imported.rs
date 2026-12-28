// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that a module sees and does not declare: those of its imports, then those of the
//! bundled std. Their types are named by the module that declares them, so each one is spelled for
//! the reading module when a call asks for it, not for each module of the program in advance.

use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Module, TypeAnn};
use crate::project::stdlib::imported_std_extras;
use crate::type_checker::{FnSignature, std_fn_signatures};

use super::{Decls, Fact, Ret};

#[cfg(feature = "cross-module-imports")]
mod visible;

/// See the module. A declaration of the module itself is looked up before it. Both tables are made
/// at the first look-up: most files call few functions of another one, or none.
pub(super) struct Imported {
    #[cfg(feature = "cross-module-imports")]
    visible: visible::Visible,
    /// The std modules that the module imports.
    extras: BTreeSet<&'static str>,
    bundled: OnceCell<BTreeMap<&'static str, &'static FnSignature>>,
}

/// The module of the one constant of another module that the bare `name` can mean.
#[cfg(feature = "cross-module-imports")]
pub(super) fn const_owner(name: &str) -> Option<String> {
    let mut types = crate::project::active_module_table::owned_consts::bare_types(name);
    let (owner, _) = types.pop()?;
    types.is_empty().then_some(owner)
}

impl Decls {
    /// The fact of the constant of another module that the bare `name` means here: where the
    /// modules that declare one do not agree, that of the one import which gives it.
    pub(super) fn project_const(&self, name: &str) -> Option<&Fact> {
        let shared = self.project_consts.get(name)?;
        #[cfg(feature = "cross-module-imports")]
        if *shared == Fact::Unknown {
            let given = crate::project::active_module_table::owned_consts::declared_by(name);
            if let [key] = &given[..] {
                return self.project_consts.get(key).or(Some(shared));
            }
        }
        Some(shared)
    }
}

impl Imported {
    /// What `module`, the current one, sees.
    pub(super) fn of(module: &Module) -> Self {
        Self {
            #[cfg(feature = "cross-module-imports")]
            visible: visible::Visible::of(module),
            extras: imported_std_extras(module),
            bundled: OnceCell::new(),
        }
    }

    /// The bundled std, whatever the project's module table makes visible: a project build
    /// resolves `string_len` or `vec_push` with no `use`, and `mindc check` of the same file reads
    /// the bundled declarations, so both must see the same ones.
    fn bundled(&self, name: &str) -> Option<&'static FnSignature> {
        let all = self.bundled.get_or_init(|| {
            let mut all = BTreeMap::new();
            for found in std_fn_signatures(self.extras.clone()) {
                all.entry(found.0.as_str()).or_insert(found);
            }
            all
        });
        all.get(name).copied()
    }

    fn has(&self, name: &str) -> bool {
        #[cfg(feature = "cross-module-imports")]
        if self.visible.find(name).is_some() {
            return true;
        }
        self.bundled(name).is_some()
    }

    fn params(&self, name: &str) -> Option<Vec<TypeAnn>> {
        #[cfg(feature = "cross-module-imports")]
        if let Some(found) = self.visible.find(name) {
            return Some(self.visible.params(found));
        }
        self.bundled(name).map(|found| found.1.clone())
    }

    /// An imported declaration with no result type may return anything: its body is not visible
    /// here.
    fn ret(&self, name: &str) -> Option<Ret> {
        let ret = |ty: Option<TypeAnn>| ty.map_or(Ret::Invisible, Ret::Ty);
        #[cfg(feature = "cross-module-imports")]
        if let Some(found) = self.visible.find(name) {
            return Some(ret(self.visible.ret(found)));
        }
        self.bundled(name).map(|found| ret(found.2.clone()))
    }

    /// `name` with the module in front that declares it.
    fn keyed(&self, name: &str) -> Option<String> {
        #[cfg(feature = "cross-module-imports")]
        if let Some((owner, _)) = self.visible.find(name).filter(|_| !name.contains('.')) {
            return Some(format!("{owner}.{name}"));
        }
        #[cfg(not(feature = "cross-module-imports"))]
        let _ = name;
        None
    }
}

impl Decls {
    /// The declared result of `callee`; `Some(None)` when two declarations disagree.
    pub(in super::super) fn declared_ret(&self, callee: &str) -> Option<Option<Ret>> {
        let own = self.returns.get(callee).cloned();
        own.or_else(|| self.imported.ret(callee).map(Some))
    }

    pub(in super::super) fn declares_ret(&self, callee: &str) -> bool {
        self.returns.contains_key(callee) || self.imported.has(callee)
    }

    /// The declared parameter types of `name`, a function whose body this module does not analyse.
    pub(in super::super) fn opaque(&self, name: &str) -> Option<Vec<TypeAnn>> {
        let own = self.opaque_params.get(name).cloned();
        own.or_else(|| self.imported.params(name))
    }

    /// `callee` with its module in front, as each key of what the calls and the results give.
    pub(in super::super) fn keyed<'a>(&'a self, callee: &'a str) -> Cow<'a, str> {
        match self.owners.get(callee) {
            Some(own) => Cow::Borrowed(own),
            None => (self.imported.keyed(callee)).map_or(Cow::Borrowed(callee), Cow::Owned),
        }
    }
}
