// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Records in the lane. The value of a record is the address of its fields, so a record type is
//! the i64 word here, and the compiler marked `nbrecs01` judges which record stands where
//! (`examples/mindc_mind/nb_rec_type.mind`). Without the mark the table is empty, and each
//! record keeps its refusal (`lane.type.named`, `lane.source.struct`).

use super::names::scalar_named;
use super::types::Ty;
use crate::ast::{Node, TypeAnn};
use std::collections::{BTreeMap, BTreeSet};

/// The records that an image declares, and the type of a field by its name.
#[derive(Clone, Debug, Default)]
pub(super) struct Records {
    names: BTreeSet<String>,
    /// `Never` fits each place: two records give the name to fields of two types.
    fields: BTreeMap<String, Ty>,
    /// The compiler lowers `Option<T>` and `Result<T, E>` (`sums.rs`).
    pub(super) sums: bool,
    /// The compiler makes a `match` on a number a chain of compares (`nb_parse_match.mind`): the one
    /// that lowers a sum does.
    pub(super) numbers: bool,
}

pub(super) static NO_RECORDS: Records = Records {
    names: BTreeSet::new(),
    fields: BTreeMap::new(),
    sums: false,
    numbers: false,
};

impl Records {
    /// No record yet. `sums`: the compiler lowers `Option<T>` and `Result<T, E>`.
    pub(super) fn with_sums(sums: bool) -> Self {
        Records {
            sums,
            numbers: sums,
            ..Records::default()
        }
    }

    /// Add the records of `items`. A text keeps its own rule and is none.
    pub(super) fn declare(&mut self, items: &[Node]) {
        let mut declared = Vec::new();
        for item in items {
            if let Node::StructDef { name, fields, .. } = item {
                declared.extend(fields);
                if name != "String" {
                    self.names.insert(name.clone());
                }
            }
        }
        for field in declared {
            let ty = scalar_named(&field.ty, self).unwrap_or(Ty::Never);
            let known = self.fields.entry(field.name.clone()).or_insert(ty);
            if *known != ty {
                *known = Ty::Never;
            }
        }
    }

    pub(super) fn any(&self) -> bool {
        !self.names.is_empty()
    }

    /// The IR type of a call that only the lowering of a record or a sum writes: its block, and
    /// the store in an f64 field, which converts whatever it gets. A source call is unknown.
    pub(super) fn ir_type(&self, name: &str, args: &[Ty]) -> Option<Ty> {
        match (name, args) {
            ("__mind_alloc_checked", [Ty::I64]) if self.any() || self.sums => Some(Ty::I64),
            ("__mind_conv_f64", [Ty::F64]) if self.any() => Some(Ty::F64),
            _ => None,
        }
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    /// The type of the field `name`, a word when no record has it: `addr` and `len` of a text.
    pub(super) fn field(&self, name: &str) -> Ty {
        self.fields.get(name).copied().unwrap_or(Ty::I64)
    }

    /// A list type whose elements the compiler takes: `i64` or a declared record.
    pub(super) fn is_list(&self, ann: &TypeAnn) -> bool {
        super::lists::is_list(ann)
            && !matches!(ann, TypeAnn::Generic { args, .. }
                if matches!(args.as_slice(), [TypeAnn::Named(name)] if !self.has(name)))
    }
}
