// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The keys of a set or map literal that are texts by their type: two of them are one key when
//! their bytes are equal, also where the string analysis does not know who made the record.

use super::ty::Ty;
use super::{Engine, Typer};
use crate::ast::{Node, TypeAnn};
use crate::eval::string_equality::{mark_text_key, text_key};

/// The key type of `map<K, V>`.
pub(super) fn key_of(map: &TypeAnn) -> Option<&TypeAnn> {
    match map {
        TypeAnn::Generic { name, args } if name == "map" => args.first(),
        _ => None,
    }
}

impl Typer<'_> {
    /// Mark `key`, a value of the type `ty` at a place of the type `place`, when one is a text.
    pub(super) fn text_key(&mut self, key: &mut Node, ty: &Ty, place: Option<&TypeAnn>) {
        if self.engine != Engine::Lowering || text_key(key).is_some() {
            return;
        }
        let std = |name: &str| name == "string" || self.decls.is_std(name, "std.string.String");
        let place = place.map(|place| Ty::Is(self.decls.resolve(place)));
        let texts = [Some(ty), place.as_ref()].into_iter().flatten();
        if texts.filter_map(Ty::name).any(std) {
            mark_text_key(key);
            self.changed = true;
        }
    }
}
