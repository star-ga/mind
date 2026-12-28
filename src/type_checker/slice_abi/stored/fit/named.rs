// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A named part of a variant, `E::F { x: 300 }`, refuses a literal outside of its type, as a part in
//! parentheses and a field of a struct do.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::super::{StructFieldTypes, canonical};
use super::super::Stores;
use super::super::types::Ty;
use crate::ast::{Node, TypeAnn};
use crate::diagnostics::Diagnostic;
use crate::type_checker::nerve_walk;

/// The written type of the part `field` of the variant `path` of an enum of `items`, or of one
/// that the project declares.
fn part_type(items: &[Node], path: &str, field: &str) -> Option<TypeAnn> {
    let (of, variant) = path.rsplit_once("::")?;
    let own = items.iter().find_map(|item| match item {
        Node::EnumDef { name, variants, .. } if name == of => {
            variants.iter().find(|found| found.name == variant)
        }
        _ => None,
    });
    if let Some(own) = own {
        let at = own.field_names.iter().position(|name| name == field)?;
        return own.payload.get(at).map(canonical);
    }
    #[cfg(feature = "cross-module-imports")]
    return crate::ir::with_global_enums(|global| {
        let names = global.qualified.struct_field_names.get(path)?;
        let at = names.iter().position(|name| name == field)?;
        global
            .qualified
            .payload_types
            .get(path)?
            .get(at)
            .map(canonical)
    });
    #[cfg(not(feature = "cross-module-imports"))]
    None
}

/// Refuse each literal of a named part of a variant in `items` that its type does not hold.
pub(super) fn literals(items: &[Node], src: &str, file: Option<&str>, errs: &mut Vec<Diagnostic>) {
    let fields = StructFieldTypes::default();
    let mut found = Vec::new();
    for item in items {
        nerve_walk::walk(item, &mut |node| {
            let Node::StructLit {
                name,
                fields: parts,
                ..
            } = node
            else {
                return;
            };
            for part in parts {
                if let Some(ty) = part_type(items, name, &part.name) {
                    found.push((part.value.clone(), ty));
                }
            }
        });
    }
    let mut stores = Stores {
        fields: &fields,
        captured: &mut Default::default(),
        open: Vec::new(),
        mixed: None,
        widened: None,
        names: Vec::new(),
        assigned: Default::default(),
        result: None,
        lengths: Vec::new(),
        open_reads: Vec::new(),
        given: Vec::new(),
        held: Vec::new(),
        small_reads: Vec::new(),
        counters: Vec::new(),
        counted: false,
        src,
        file,
        errs,
    };
    for (value, ty) in &found {
        stores.literal_place(value, ty);
        stores.wide_store(value, &Ty::High, ty, "a part of a variant");
    }
}
