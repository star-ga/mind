// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The enums and structs that the file itself declares.

use super::{Enums, Variants};
use crate::ast::{Node, Span, TypeAnn};

impl Enums<'_, '_> {
    /// The declarations of this file, also those of its `module` blocks.
    pub(super) fn collect(
        &mut self,
        items: &[Node],
        path: &str,
        headers: &[(Span, String)],
        names: &mut Vec<String>,
    ) {
        for item in items {
            match item {
                Node::EnumDef { name, variants, .. } => {
                    let own = variants.iter().map(|v| {
                        let shape = (v.payload.len(), v.field_names.clone());
                        (v.name.clone(), shape)
                    });
                    let own: Variants = own.collect();
                    names.extend(own.keys().cloned());
                    let plain = variants.iter().zip(0..);
                    let plain = plain.filter(|(v, at)| v.payload.is_empty() && v.number == *at);
                    let places = plain.map(|(v, at)| (format!("{name}::{}", v.name), at));
                    self.places.extend(places);
                    self.types.insert(name.clone());
                    if !path.is_empty() {
                        self.declare(format!("{path}::{name}"), own.clone());
                    }
                    self.declare(name.clone(), own);
                }
                Node::StructDef { name, .. } => {
                    self.types.insert(name.clone());
                }
                Node::TypeAlias {
                    name,
                    target: TypeAnn::Named(target),
                    ..
                } => {
                    self.aliases.insert(name.clone(), target.clone());
                }
                Node::Block { stmts, span } => {
                    let header = headers.iter().find(|(at, _)| at == span);
                    let inner = match header {
                        Some((_, name)) if path.is_empty() => name.replace('.', "::"),
                        Some((_, name)) => format!("{path}::{name}"),
                        None => path.to_string(),
                    };
                    self.collect(stmts, &inner, headers, names);
                }
                _ => {}
            }
        }
    }

    fn declare(&mut self, owner: String, own: Variants) {
        let first = self.local.insert(owner.clone());
        let slot = self.owners.entry(owner).or_default();
        if first {
            *slot = Some(own);
        } else if slot.as_ref() != Some(&own) {
            *slot = None;
        }
    }
}
