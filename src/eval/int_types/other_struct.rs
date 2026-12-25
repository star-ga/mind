// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A struct pattern on a value that has another struct.
//!
//! Its fields are no such fields: the build and `mindc test` refused it, and `mindc check` did
//! not, for this pass is the one that knows the type of the matched value. The check asks it
//! here. It reports only a value whose struct is known; where it is not, the build decides.

use super::{Engine, Ty, Typer, doubt, lowering_table};
use crate::ast::{Module, Span};
use crate::eval::{callees, type_aliases::LocalTypeAliases};

/// The places of the matched values that have another struct than their pattern names, in a
/// module whose struct patterns are written out (`struct_patterns`).
pub(crate) fn other_structs(module: &Module) -> Vec<Span> {
    let aliases = LocalTypeAliases::new(&module.items);
    let _active = aliases.install();
    callees::install(module, &aliases);
    let table = lowering_table(module);
    let mut typer = Typer::new(&table, Engine::Lowering);
    typer.stores = doubt::stores(module, typer.engine);
    typer.items(module);
    let places = typer.other_structs.into_iter();
    places.map(|(start, end)| Span::new(start, end)).collect()
}

impl Typer<'_> {
    /// Keep the place `at` of a refused matched value when `ty` is a struct.
    pub(super) fn note_other_struct(&mut self, at: Span, ty: &Ty) {
        let owner = self.decls.owner();
        let schemas = self.decls.schemas();
        let fields = |name: &str| schemas.fields(name, owner.as_deref()).is_some();
        if ty.name().is_some_and(fields) {
            self.other_structs.insert((at.start(), at.end()));
        }
    }
}
