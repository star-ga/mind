// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Does the bare name of a record or an enum mean two types in a module? A line `use a.Name;`
//! names one, and release 0.10.8 took the one of another import for it. The name is refused as a
//! type where a value of another record of that name with other fields, or of another enum of that
//! name, can come to the module by its types.

use std::collections::{BTreeMap, BTreeSet};

use super::super::{Registry, canonical_module, last_part};
use crate::ast::TypeAnn;

mod coming;
pub(crate) use coming::Graph;

/// The records of the project by their owners: the names of the fields and their types.
type Records = BTreeMap<String, (Vec<String>, Vec<TypeAnn>)>;

/// The two types that a bare name means.
pub(crate) struct TwoTypes {
    /// `a.Name` of the line `use a.Name;`.
    pub(crate) own: String,
    /// `b.Name`, the first other one that can come.
    pub(crate) other: String,
    /// `record`, `enum`, or `type` where one is a record and the other an enum.
    pub(crate) kind: &'static str,
    /// Did release 0.10.8 take `other`? It did where that file alone is imported whole.
    pub(crate) is_the_one_of_0108: bool,
    /// Can another file write `other`? An `export` list can leave it out.
    pub(crate) is_given: bool,
}

/// Compares the records of a project.
struct Layouts<'a> {
    registry: &'a Registry,
    records: &'a Records,
    /// The pairs that are compared already.
    seen: BTreeSet<[String; 2]>,
}

impl Layouts<'_> {
    /// Have the records `a` and `b` the same fields in one order, each of one type? Two enums are
    /// never one type: the word of a variant holds the number of its enum.
    fn are_one(&mut self, a: &str, b: &str) -> bool {
        if a == b || !self.seen.insert([a.to_string(), b.to_string()]) {
            return true;
        }
        let owner = |record: &str| {
            record
                .rsplit_once('.')
                .map_or("", |(file, _)| file)
                .to_string()
        };
        let owners = [owner(a), owner(b)];
        match (self.records.get(a), self.records.get(b)) {
            (Some(a), Some(b)) => a.0 == b.0 && self.are_one_each(&a.1, &b.1, &owners),
            _ => false,
        }
    }

    /// Is each type of `a` the one of `b` at its place? The files `of` write them.
    fn are_one_each(&mut self, a: &[TypeAnn], b: &[TypeAnn], of: &[String; 2]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| self.is_one(a, b, of))
    }

    fn is_one(&mut self, a: &TypeAnn, b: &TypeAnn, of: &[String; 2]) -> bool {
        use TypeAnn::{Array, Generic, Named, Ref, Slice, Tuple};
        match (a, b) {
            (Named(a), Named(b)) => {
                let registry = self.registry;
                let source = |name: &String, file: &String| {
                    let source = registry.meaning_of(name, file);
                    source.map_or_else(|| name.clone(), |source| registry.denotation(&source))
                };
                self.are_one(&source(a, &of[0]), &source(b, &of[1]))
            }
            (Generic { name: a, args: x }, Generic { name: b, args: y }) => {
                a == b && self.are_one_each(x, y, of)
            }
            (Tuple { elements: x }, Tuple { elements: y }) => self.are_one_each(x, y, of),
            (
                Array {
                    element: x,
                    length: a,
                },
                Array {
                    element: y,
                    length: b,
                },
            ) => a == b && self.is_one(x, y, of),
            (Slice { element: x, .. }, Slice { element: y, .. })
            | (Ref { target: x, .. }, Ref { target: y, .. }) => self.is_one(x, y, of),
            _ => a == b,
        }
    }
}

impl Registry {
    /// The types that the bare `name` of a line `use a.Name;` means, where another type of that name
    /// is one of the types `coming`.
    pub(crate) fn two_types<'a>(
        &self,
        name: &str,
        (imports, current): (&[String], Option<&str>),
        coming: impl Fn() -> &'a BTreeSet<String>,
        records: &Records,
    ) -> Option<TwoTypes> {
        let declared = |path: &str| {
            let short = path.strip_prefix("crate.").unwrap_or(path).to_string();
            let mut both = [canonical_module(path), short].into_iter();
            both.find(|path| self.declared_types.contains(path))
        };
        let mut named = imports.iter().filter(|import| last_part(import) == name);
        let own = named.find_map(|import| declared(import))?;
        if current.is_some_and(|module| declared(&format!("{module}.{name}")).is_some()) {
            return None;
        }
        let meant = self.denotation(&own);
        // A record is `owner.Name`, and an enum is `owner::Name` or, as the only one, `Name`.
        let kind = |of: &String| match records.contains_key(of) {
            true => Some("record"),
            false => (of.contains("::") || !of.contains('.')).then_some("enum"),
        };
        let own_kind = kind(&meant)?;
        // The path of an item, as `a.Name`, stands behind the one of its file.
        let is_whole = |source: &str| {
            let file = source.rsplit_once('.').map_or("", |(file, _)| file);
            let item = format!("{file}.");
            let next = |at: usize| imports.get(at + 1).is_some_and(|i| i.starts_with(&item));
            let mut at = imports.iter().enumerate();
            let is_it = |import: &str| canonical_module(import) == canonical_module(file);
            at.any(|(at, import)| is_it(import) && !next(at))
        };
        // The walk leaves std out: its types come by an import of the module.
        let comes = |source: &String| match source.starts_with("std.") {
            true => is_whole(source),
            false => coming().contains(source),
        };
        // Each other type once, also where an alias names it.
        let mut others = BTreeMap::new();
        for source in self
            .declared_types
            .iter()
            .filter(|source| last_part(source) == name)
        {
            let other = self.denotation(source);
            let mut layouts = Layouts {
                registry: self,
                records,
                seen: BTreeSet::new(),
            };
            if kind(&other).is_some() && !layouts.are_one(&meant, &other) && comes(source) {
                others.entry(other).or_insert(source);
            }
        }
        let (denoted, other) = others.first_key_value()?;
        let short = |path: &str| path.strip_prefix("crate.").unwrap_or(path).to_string();
        // It read an alias as the type of the `use`.
        let is_alias = self.alias_written.contains_key(*other);
        Some(TwoTypes {
            own: short(&own),
            other: short(other),
            kind: kind(denoted)
                .filter(|kind| *kind == own_kind)
                .unwrap_or("type"),
            is_the_one_of_0108: others.len() == 1
                && !is_alias
                && is_whole(other)
                && !is_whole(&own),
            is_given: self.exported_types.contains(*other),
        })
    }
}
