// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names that a closure captures. Its record holds each one in a slot of 64 bits, so the
//! declared field says `i64`; the value has the type that the name has where the closure stands.

use std::collections::{BTreeMap, BTreeSet};

use super::static_call::VARIANT_FIELD;
use super::uses::{self, Uses};
use super::{Stores, canonical, status, types::Ty};
use crate::ast::{ClosureData, Module, Span, StructLitField, TypeAnn};
use crate::type_checker::split_enum_variant_path;

/// The type of each captured name, by the record of its closure. The function that holds a
/// closure is checked before the function that the closure became.
#[derive(Default)]
pub(crate) struct Captured {
    types: BTreeMap<(String, String), Ty>,
    /// The functions of the file that give memory which they fill (`addresses`).
    pub(super) builders: BTreeSet<String>,
    /// What the function that is checked does with its names.
    pub(super) uses: Uses,
    /// Where an address surely leaves the program as a number.
    pub(super) leaves: BTreeSet<usize>,
    /// Where a `main` without a result type ends in an expression.
    pub(super) ends: status::Ends,
    /// The address of the last load or store.
    pub(super) loaded: Option<Span>,
}

impl Captured {
    pub(crate) fn of(module: &Module) -> Self {
        let mut found = Captured::default();
        uses::builders(&module.items, &mut found.builders);
        found.leaves = crate::certain_address::certain(module);
        found.ends = status::ends(module);
        found
    }

    fn read(&self, of: &Ty, field: &str) -> Option<Ty> {
        let Ty::Is(TypeAnn::Named(name)) = of else {
            return None;
        };
        self.types.get(&(name.clone(), field.to_string())).cloned()
    }
}

impl Stores<'_> {
    pub(super) fn closure(&mut self, data: &ClosureData) {
        let mark = self.names.len();
        let ret = data.ret_type.as_ref().map(canonical);
        let outer = std::mem::replace(&mut self.result, ret);
        for param in &data.params {
            self.bind(&param.name, Ty::Is(canonical(&param.ty)), true);
        }
        self.body(&data.body);
        self.result = outer;
        self.names.truncate(mark);
    }

    pub(super) fn field(&self, of: &Ty, field: &str) -> Ty {
        let captured = self.captured.read(of, field);
        captured.unwrap_or_else(|| of.field(field, self.fields))
    }

    pub(super) fn struct_lit(&mut self, name: &str, fields: &[StructLitField], span: Span) -> Ty {
        let owner = Ty::Is(canonical(&TypeAnn::Named(name.to_string())));
        // The environment of a closure: the name of a closure has a rule of its own (E2037).
        let key = name.strip_prefix("__clenv_");
        let closure = key.is_some_and(|key| key == span.start().to_string());
        let variant = split_enum_variant_path(name).is_some();
        let place = if variant { VARIANT_FIELD } else { "a field" };
        for field in fields {
            let ty = owner.field(&field.name, self.fields);
            let found = self.store(&field.value, Some(ty), place);
            if closure {
                let at = (name.to_string(), field.name.clone());
                self.captured.types.insert(at, found);
            }
        }
        if closure { Ty::Unknown } else { owner }
    }
}
