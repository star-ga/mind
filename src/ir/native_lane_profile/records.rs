// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The records that a walked text sees. The type of a record is its declaration, never its bare
//! name or the names of its fields, and a field is looked up by its record and its name.
//!
//! A program sees `String`, its own records, and the records of std that a function of the closed
//! list `std_open` gives or takes (`Args`). The fields of the last ones are not its business: it
//! hands them on and nothing else. Without the mark `nbrecs01` of the compiler a program sees
//! `String` only, and each other record keeps its refusal (`lane.type.named`, `lane.source.struct`).
//!
//! A body of std is the shipped text, type-checked with its module. There a record is the i64 word
//! of its address, as the store of `string_push_byte` needs it.

use super::names::scalar_named;
use super::types::{Cell, Check, Ty};
use crate::ast::{Node, TypeAnn};
use std::collections::BTreeSet;

/// A record by its place in [`Records`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecordId(usize);

/// The record of a text, `String`: a program reads its fields. It makes one by a literal in
/// quotes and writes no field of one.
pub(super) const TEXT: RecordId = RecordId(0);
const TEXT_FIELDS: [&str; 3] = ["addr", "len", "cap"];

#[derive(Clone, Debug)]
struct Record {
    name: String,
    /// The fields of a record of the program in declared order, `None` for one of std.
    fields: Option<Vec<(String, Check<Ty>)>>,
}

/// The records of one text. The record `RecordId(n)` is `known[n - 1]`.
#[derive(Clone, Debug, Default)]
pub(super) struct Records {
    known: Vec<Record>,
    /// A body of std: the records that it may name, each one a word.
    words: Option<BTreeSet<String>>,
    /// The compiler lowers `Option<T>` and `Result<T, E>` (`sums.rs`).
    pub(super) sums: bool,
    /// The compiler makes a `match` on a number a chain of compares (`nb_parse_match.mind`): the one
    /// that lowers a sum does.
    pub(super) numbers: bool,
    /// The compiler has refused the program without a reason: the walk looks for it (`pointer_casts`).
    pub(super) behind_refusal: bool,
}

pub(super) static NO_RECORDS: Records = Records {
    known: Vec::new(),
    words: None,
    sums: false,
    numbers: false,
    behind_refusal: false,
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

    /// What a body of std sees: `String` and the records `names`.
    pub(super) fn words(names: BTreeSet<String>, sums: bool) -> Self {
        Records {
            known: Vec::new(),
            words: Some(names),
            sums,
            numbers: sums,
            behind_refusal: false,
        }
    }

    /// Add a record of std that a program hands on.
    pub(super) fn declare_closed(&mut self, name: &str) {
        if !self.known.iter().any(|record| record.name == name) {
            self.known.push(Record {
                name: name.to_string(),
                fields: None,
            });
        }
    }

    /// Add the records that the program declares. A name that two of them have, or that one of std
    /// has too, is refused at its declaration (`admit::source_facts`).
    pub(super) fn declare(&mut self, items: &[Node]) {
        let declared = items.iter().filter_map(|item| match item {
            Node::StructDef { name, fields, .. } => Some((name, fields)),
            _ => None,
        });
        let declared: Vec<_> = declared.collect();
        let first = self.known.len();
        self.known.extend(declared.iter().map(|(name, _)| Record {
            name: (*name).clone(),
            fields: Some(Vec::new()),
        }));
        // A field can name a record that stands behind its own.
        for (at, (_, fields)) in declared.iter().enumerate() {
            let typed = |field: &crate::ast::Field| {
                let ty = scalar_named(&field.ty, self);
                (field.name.clone(), ty)
            };
            let fields = fields.iter().map(typed).collect();
            self.known[first + at].fields = Some(fields);
        }
    }

    /// The names of the records of std that the program sees.
    pub(super) fn closed(&self) -> impl Iterator<Item = &str> {
        let closed = self.known.iter().filter(|record| record.fields.is_none());
        closed.map(|record| record.name.as_str())
    }

    /// The type that the name of a record means.
    pub(super) fn named(&self, name: &str) -> Option<Ty> {
        if let Some(words) = &self.words {
            return (name == "String" || words.contains(name)).then_some(Ty::I64);
        }
        if name == "String" {
            return Some(Ty::Record(TEXT));
        }
        let at = self.known.iter().position(|record| record.name == name)?;
        Some(Ty::Record(RecordId(at + 1)))
    }

    /// The list that the compiler takes for `ann`: of `i64`, or of a record of the program.
    pub(super) fn list(&self, ann: &TypeAnn) -> Option<Ty> {
        let TypeAnn::Generic { args, .. } = ann else {
            return None;
        };
        if !super::lists::is_list(ann) {
            return None;
        }
        match args.as_slice() {
            [TypeAnn::Named(name)] => match self.named(name)? {
                Ty::Record(id) if self.fields(id).is_some() => Some(Ty::List(Cell::Record(id))),
                _ => None,
            },
            _ => Some(Ty::List(Cell::Word)),
        }
    }

    /// The fields of a record of the program: a literal makes one and a store changes one.
    pub(super) fn fields(&self, id: RecordId) -> Option<&[(String, Check<Ty>)]> {
        let RecordId(place) = id;
        self.known.get(place.checked_sub(1)?)?.fields.as_deref()
    }

    /// The type of the field `name` of a value of the type `of`, when it has one.
    pub(super) fn field(&self, of: Ty, name: &str) -> Option<Check<Ty>> {
        match of {
            // In a body of std each field is a word.
            _ if self.words.is_some() => Some(Ok(Ty::I64)),
            Ty::Record(TEXT) => TEXT_FIELDS.contains(&name).then_some(Ok(Ty::I64)),
            Ty::Record(id) => {
                let mut fields = self.fields(id)?.iter();
                fields.find(|(of, _)| of == name).map(|(_, ty)| ty.clone())
            }
            _ => None,
        }
    }

    /// A body of std that may make the record `name`: a literal of words.
    pub(super) fn makes_words(&self, name: &str) -> bool {
        self.words
            .as_ref()
            .is_some_and(|words| words.contains(name))
    }

    /// The IR type of a call that only the lowering of a record or a sum writes: its block, and
    /// the store in an f64 field, which converts whatever it gets. A source call is unknown.
    pub(super) fn ir_type(&self, name: &str, args: &[Ty]) -> Option<Ty> {
        let made = |record: &Record| record.fields.is_some();
        let words = self.words.as_ref().is_some_and(|words| !words.is_empty());
        let any = words || self.known.iter().any(made);
        match (name, args) {
            ("__mind_alloc_checked", [Ty::I64]) if any || self.sums => Some(Ty::I64),
            ("__mind_conv_f64", [Ty::F64]) if any => Some(Ty::F64),
            _ => None,
        }
    }
}
