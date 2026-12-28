// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Is each field of a declared record at its place in the record that is given, with the same type?
//! The two layouts are compared, never what the program reads of them.

use std::cell::RefCell;
use std::collections::BTreeSet;

use crate::ast::TypeAnn;
use crate::eval::lower::fixed_array_struct::struct_field_width;

use super::super::borders::shown;
use super::super::facts::{Decls, Fact};
use super::super::kinds::{Family, Num};
use super::bare;
use super::declared::Read;
use super::type_names::{is_collection, is_open, may_be_text};
use super::unseen::is_unseen;

/// The pairs of records whose fields are still to compare.
type Open = RefCell<Vec<(String, String)>>;

/// Is a number of the type `b` the same word as one of the type `a`: kind, width and sign? A whole
/// number that the source writes stands in 64 bits.
fn same_number(a: Num, b: Num) -> bool {
    let word = |name: &'static str| match name {
        "isize" => "i64",
        "usize" => "u64",
        name => name,
    };
    match (a, b) {
        (Num::Is(a), Num::Is(b)) => word(a) == word(b),
        (Num::Is(a), Num::Literal(..)) => matches!(word(a), "i64" | "u64"),
        (Num::Is(a), Num::Float) => a == "f64",
        _ => true,
    }
}

impl Decls {
    /// The first field of the record `a` that the record `b` has with another type, at another
    /// place, or not at all, as `A.x`. A record whose fields are not known is not judged.
    pub(super) fn other_field(&self, a: &str, b: &str) -> Option<String> {
        self.first_other(RefCell::new(vec![(a.to_string(), b.to_string())]))
    }

    /// [`Self::other_field`] for the records in two types with parts of one form.
    pub(super) fn other_field_in(&self, want: &Fact, found: &Fact) -> Option<String> {
        let part = |a: &Fact, b: &Fact| self.other_field_in(a, b);
        match (want, found) {
            (Fact::Record(a), Fact::Record(b)) if !self.one_record(a, b) => self.other_field(a, b),
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => part(a, b),
            (Fact::Map(a, k), Fact::Map(b, l)) => part(a, b).or_else(|| part(&k.0, &l.0)),
            (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => part(a, b).or_else(|| part(e, f)),
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => a.iter().zip(b).find_map(|(a, b)| part(a, b)),
            _ => None,
        }
    }

    /// Do the parts of a tuple not stand where the record `a` has its fields?
    pub(super) fn other_parts(&self, a: &str, parts: &[Fact]) -> bool {
        let Some(fields) = self.layout(a) else {
            return false;
        };
        let open = Open::default();
        let mut parts = parts.iter();
        let same = fields.iter().all(|(_, ty)| {
            let want = self.typed_fact(ty);
            let found = parts.next();
            found.is_some_and(|found| self.same_word(&want, found, &open))
        });
        !same || self.first_other(open).is_some()
    }

    /// Compare each pair of records one time, at any depth: a record can hold its own type.
    fn first_other(&self, open: Open) -> Option<String> {
        let mut seen = BTreeSet::new();
        loop {
            let pair = open.borrow_mut().pop()?;
            if !seen.insert(pair.clone()) {
                continue;
            }
            if let Some(field) = self.first_field(&pair.0, &pair.1, &open) {
                return Some(format!("{}.{field}", shown(&pair.0)));
            }
        }
    }

    fn first_field(&self, a: &str, b: &str, open: &Open) -> Option<String> {
        let (x, y) = self.layout(a).zip(self.layout(b))?;
        let width = |ty: &TypeAnn| struct_field_width(&self.resolve(ty)).0;
        let same = |at: usize, t: &TypeAnn| {
            // The field that starts at the same byte and has no other place by its name.
            let Some(there) = self.read_for(&x, &y, at) else {
                return false;
            };
            let u = &y[there].1;
            // An array with a written length stands in the record itself.
            let inline = [t, u].map(|ty| self.is_inline(ty));
            inline[0] == inline[1]
                && (!inline[0] || width(t) == width(u))
                && self.same_word(&self.typed_fact(t), &self.typed_fact(u), open)
        };
        let mut fields = x.iter().enumerate();
        let other = fields.find(|(at, (_, t))| !same(*at, t))?;
        Some(other.1.0.clone())
    }

    /// Is a value with the type `found` the same word as one of the type `want`? A type that is not
    /// known is no other one.
    fn same_word(&self, want: &Fact, found: &Fact, open: &Open) -> bool {
        if is_open(want) || is_open(found) || may_be_text(want, found) {
            return true;
        }
        let same = |a: &Fact, b: &Fact| self.same_word(a, b, open);
        let list = |fact: &Fact| match fact {
            Fact::Record(name) => is_collection(name),
            fact => matches!(fact, Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..)),
        };
        match (want, found) {
            (Fact::NotStr(_), Fact::NotStr(_)) => same_number(want.num(), found.num()),
            (Fact::Str(_), Fact::Str(_)) | (Fact::Pointer(_), Fact::Pointer(_)) => true,
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => same(a, b),
            (Fact::Map(a, k), Fact::Map(b, l)) => same(a, b) && same(&k.0, &l.0),
            // A collection of std without a written element type.
            (Fact::Record(name), _) | (_, Fact::Record(name)) if is_collection(name) => {
                list(want) && list(found)
            }
            (Fact::Record(a), Fact::Record(b)) if is_unseen(b) => is_unseen(a),
            (Fact::Record(a), Fact::Record(b)) => {
                if !self.one_record(a, b) {
                    open.borrow_mut().push((a.clone(), b.clone()));
                }
                true
            }
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
            }
            (Fact::Sum(a, e, f), Fact::Sum(b, g, h)) => {
                let families = [f.0.0, h.0.0];
                (families[0] == families[1] || families.contains(&Family::Open))
                    && same(a, b)
                    && same(e, g)
            }
            (Fact::Enum(a, _), Fact::Enum(b, _)) => self.same_numbers(&a.name, &b.name),
            (Fact::Boxed(a), Fact::Boxed(b)) => self.same_enum(a, b),
            _ => false,
        }
    }

    /// Is each variant of the plain enum `b` a number that is one of the plain enum `a`, too?
    fn same_numbers(&self, a: &str, b: &str) -> bool {
        match self.tags(a).zip(self.tags(b)) {
            Some((a, b)) => b.iter().all(|(tag, number)| a.get(tag) == Some(number)),
            None => self.same_enum(a, b),
        }
    }

    /// Is each value of the enum `b` one of the enum `a` with the same parts?
    fn same_enum(&self, a: &str, b: &str) -> bool {
        bare(a) == bare(b) || self.reads_as(a, b) == Read::Right
    }
}
