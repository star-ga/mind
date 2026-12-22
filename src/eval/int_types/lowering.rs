// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations of a module that lowers, with the owner that the import resolver selects.

use std::cell::Cell;
use std::collections::BTreeMap;

use super::decls::constant_type;
use super::{Declared, Decls, Engine, Schemas, Typer, elaborate};
use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::eval::callees;

pub(in crate::eval) struct Table {
    schemas: Schemas,
    /// The constants of the module; `None` for one without a declared type.
    constants: BTreeMap<String, Option<TypeAnn>>,
    numbers: BTreeMap<String, i64>,
    /// A call with a wrong number of arguments: it must not lower, the missing one has no value.
    pub(in crate::eval) wrong_call: Cell<Option<Span>>,
}

fn constants(items: &[Node], out: &mut Table) {
    for item in items {
        match item {
            Node::Const {
                name, ty, value, ..
            } => {
                out.constants.insert(name.clone(), constant_type(ty, value));
                if let Node::Lit(Literal::Int(number), _) = &**value {
                    out.numbers.insert(name.clone(), *number);
                }
            }
            Node::Block { stmts, .. } => constants(stmts, out),
            _ => {}
        }
    }
}

/// The table of `module`, whose callees are installed (`callees::install`).
pub(in crate::eval) fn table(module: &Module) -> Table {
    let mut found = Table {
        schemas: Schemas::new(module),
        constants: BTreeMap::new(),
        numbers: BTreeMap::new(),
        wrong_call: Cell::new(None),
    };
    constants(&module.items, &mut found);
    found
}

impl Table {
    /// See [`elaborate`].
    pub(in crate::eval) fn elaborate(&self, module: &Module) -> (Option<Module>, bool) {
        elaborate(module, self, Engine::Lowering)
    }

    /// Write the types in the constant expressions of the project: a reader lowers the value of
    /// an imported constant in its own code.
    pub(in crate::eval) fn type_project_consts(&self) {
        crate::ir::map_project_consts(&|value| Typer::new(self, Engine::Lowering).item(value));
    }
}

/// The type of the constant `name` that the module imports: an inlined constant has a bare
/// name, so several modules may declare it, and then only an imported one counts.
#[cfg(feature = "cross-module-imports")]
fn imported_constant(name: &str) -> Option<TypeAnn> {
    // A complete name (`qualified_consts`) has one owner.
    let (module, bare) = name
        .rsplit_once('.')
        .map_or((None, name), |(module, bare)| (Some(module), bare));
    let mut found = crate::qualified_enums::imported_const_declared_types(bare);
    found.retain(|(owner, _)| module.is_none_or(|module| module == owner));
    let imports = crate::ir::with_global_enums(|g| {
        let owner = crate::qualified_enums::current_module_path()?;
        g.qualified.module_imports.get(&owner).cloned()
    });
    let imported = |owner: &str| {
        let of = |import: &String| owner == import || owner.strip_prefix("crate.") == Some(import);
        imports.as_ref().is_some_and(|list| list.iter().any(of))
    };
    let mut types = found.iter().filter(|(owner, _)| imported(owner));
    let first = types.next().or_else(|| found.first())?;
    let read =
        |(owner, ty): &(String, TypeAnn)| crate::qualified_enums::canonical_type_from(ty, owner);
    let ty = read(first);
    types.all(|other| read(other) == ty).then_some(ty)
}

#[cfg(not(feature = "cross-module-imports"))]
fn imported_constant(_name: &str) -> Option<TypeAnn> {
    None
}

impl Decls for Table {
    fn callee(&self, name: &str, span: Span) -> Option<Declared> {
        callees::signature(name, span)
    }

    fn method(&self, function: &str) -> Option<Declared> {
        callees::signature_of(function)
    }

    fn constant(&self, name: &str, _span: Span) -> Option<TypeAnn> {
        let own = self.constants.get(name).cloned();
        own.unwrap_or_else(|| imported_constant(name))
    }

    fn wrong_call(&self, span: Span) {
        self.wrong_call.set(Some(span));
    }

    fn number(&self, name: &str) -> Option<i64> {
        self.numbers.get(name).copied()
    }

    fn owner(&self) -> Option<String> {
        #[cfg(feature = "cross-module-imports")]
        return crate::qualified_enums::current_module_path();
        #[cfg(not(feature = "cross-module-imports"))]
        None
    }

    fn schemas(&self) -> &Schemas {
        &self.schemas
    }
}
