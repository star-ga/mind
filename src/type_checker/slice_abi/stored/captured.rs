// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names that a closure captures. Its record holds each one in a slot of 64 bits, so the
//! declared field says `i64`; the value has the type that the name has where the closure stands.

use std::collections::BTreeMap;

use super::{Stores, canonical, types::Ty};
use crate::ast::{Span, StructLitField, TypeAnn};

/// The type of each captured name, by the record of its closure. The function that holds a
/// closure is checked before the function that the closure became.
#[derive(Default)]
pub(crate) struct Captured(BTreeMap<(String, String), Ty>);

impl Captured {
    fn read(&self, of: &Ty, field: &str) -> Option<Ty> {
        let Ty::Is(TypeAnn::Named(name)) = of else {
            return None;
        };
        self.0.get(&(name.clone(), field.to_string())).cloned()
    }
}

impl Stores<'_> {
    pub(super) fn field(&self, of: &Ty, field: &str) -> Ty {
        let captured = self.captured.read(of, field);
        captured.unwrap_or_else(|| of.field(field, self.fields))
    }

    pub(super) fn struct_lit(&mut self, name: &str, fields: &[StructLitField], span: Span) -> Ty {
        let owner = Ty::Is(canonical(&TypeAnn::Named(name.to_string())));
        // The environment of a closure: the name of a closure has a rule of its own (E2037).
        let key = name.strip_prefix("__clenv_");
        let closure = key.is_some_and(|key| key == span.start().to_string());
        for field in fields {
            let ty = owner.field(&field.name, self.fields);
            let found = self.store(&field.value, Some(ty), "a field");
            if closure {
                let at = (name.to_string(), field.name.clone());
                self.captured.0.insert(at, found);
            }
        }
        if closure { Ty::Unknown } else { owner }
    }
}
